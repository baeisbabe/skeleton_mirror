"""Build synchronized Fit3D MediaPipe/NTU and Vicon phase windows."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np

from project_paths import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.skeleton_conversion import (mediapipe_landmarks_to_array, mediapipe_landmarks_to_ntu)
from preprocessing.audit_fit3d_pairwise import (
    AuditError,
    Fit3DJob,
    discover_subject_jobs,
    load_vicon,
)
from preprocessing.fit3d_pairwise_config import PairwiseConfig, load_config
from preprocessing.fit3d_pairwise_io import (
    atomic_save_npz,
    atomic_write_json,
    completion_is_valid,
    sha256_file,
    write_completion_marker,
)


def linear_resample(sequence: np.ndarray, target_length: int) -> np.ndarray:
    values = np.asarray(sequence, dtype=np.float32)
    if values.ndim < 1 or len(values) < 2:
        raise ValueError("Linear resampling requires at least two frames")
    if target_length < 1:
        raise ValueError("Target length must be positive")
    source_x = np.arange(len(values), dtype=np.float64)
    target_x = np.linspace(0.0, float(len(values) - 1), target_length)
    flat = values.reshape(len(values), -1)
    result = np.empty((target_length, flat.shape[1]), dtype=np.float32)
    for column in range(flat.shape[1]):
        result[:, column] = np.interp(
            target_x,
            source_x,
            flat[:, column],
        )
    return result.reshape((target_length,) + values.shape[1:])


def nearest_resample_mask(mask: np.ndarray, target_length: int) -> np.ndarray:
    source = np.asarray(mask, dtype=bool)
    if source.ndim != 1 or len(source) < 1:
        raise ValueError("Detection mask must contain at least one frame")
    if target_length < 1:
        raise ValueError("Target length must be positive")
    indices = np.rint(
        np.linspace(0, len(source) - 1, target_length)
    ).astype(np.int64)
    return source[indices]


def build_phase_windows(
    ntu: np.ndarray,
    vicon: np.ndarray,
    detected: np.ndarray,
    config: PairwiseConfig,
) -> dict[str, np.ndarray]:
    ntu_values = np.asarray(ntu, dtype=np.float32)
    vicon_values = np.asarray(vicon, dtype=np.float32)
    detected_values = np.asarray(detected, dtype=bool)
    if not (
        len(ntu_values) == len(vicon_values) == len(detected_values)
    ):
        raise ValueError("NTU, Vicon, and detection mask require matching frame counts")
    if ntu_values.ndim != 3 or ntu_values.shape[1:] != (3, 25):
        raise ValueError(f"Expected NTU shape (T, 3, 25), got {ntu_values.shape}")
    if vicon_values.ndim != 3 or vicon_values.shape[1:] != (25, 3):
        raise ValueError(f"Expected Vicon shape (T, 25, 3), got {vicon_values.shape}")
    if detected_values.ndim != 1:
        raise ValueError(f"Expected detection mask shape (T,), got {detected_values.shape}")

    ntu_128 = linear_resample(ntu_values, config.resample_frames)
    vicon_128 = linear_resample(vicon_values, config.resample_frames)
    detected_128 = nearest_resample_mask(detected_values, config.resample_frames)
    ntu_windows: list[np.ndarray] = []
    vicon_windows: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for start in config.phase_starts:
        end = start + config.window_frames
        if end > config.resample_frames:
            raise ValueError(f"Phase window exceeds resampled length: {start}:{end}")
        ntu_windows.append(ntu_128[start:end].transpose(1, 0, 2)[..., None])
        vicon_windows.append(vicon_128[start:end])
        masks.append(detected_128[start:end])
    return {
        "mediapipe_windows": np.stack(ntu_windows),
        "vicon_windows": np.stack(vicon_windows),
        "detected_windows": np.stack(masks),
        "vicon_repetition": vicon_128,
    }


def pose_result_arrays(result: object) -> tuple[np.ndarray, np.ndarray, bool]:
    landmarks = getattr(result, "pose_landmarks", None)
    if landmarks is None:
        return (
            np.zeros((33, 4), dtype=np.float32),
            np.zeros((3, 25), dtype=np.float32),
            False,
        )
    return (
        mediapipe_landmarks_to_array(landmarks),
        mediapipe_landmarks_to_ntu(landmarks),
        True,
    )


def extract_frames(
    frames: Iterable[np.ndarray],
    pose: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mp_frames: list[np.ndarray] = []
    ntu_frames: list[np.ndarray] = []
    detected: list[bool] = []
    for frame in frames:
        mp33, ntu25, found = pose_result_arrays(pose.process(frame))
        mp_frames.append(mp33)
        ntu_frames.append(ntu25)
        detected.append(found)
    if not mp_frames:
        raise AuditError("MediaPipe extraction received no frames")
    return (
        np.stack(mp_frames).astype(np.float32),
        np.stack(ntu_frames).astype(np.float32),
        np.asarray(detected, dtype=bool),
    )


def extract_video(
    video_path: Path,
    frame_count: int,
    config: PairwiseConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2
    import mediapipe as mp

    if frame_count < 1:
        raise AuditError(f"Vicon frame count must be positive: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise AuditError(f"Unable to open RGB video: {video_path}")
    settings = config.mediapipe
    pose = mp.solutions.pose.Pose(
        static_image_mode=bool(settings["static_image_mode"]),
        model_complexity=int(settings["model_complexity"]),
        smooth_landmarks=bool(settings["smooth_landmarks"]),
        enable_segmentation=bool(settings["enable_segmentation"]),
        min_detection_confidence=float(settings["min_detection_confidence"]),
        min_tracking_confidence=float(settings["min_tracking_confidence"]),
    )
    mp_frames: list[np.ndarray] = []
    ntu_frames: list[np.ndarray] = []
    detected: list[bool] = []
    try:
        for frame_index in range(frame_count):
            ok, bgr = capture.read()
            if not ok:
                raise AuditError(
                    f"RGB shorter than Vicon while decoding {video_path}: "
                    f"failed at frame {frame_index} of {frame_count}"
                )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp33, ntu25, found = pose_result_arrays(pose.process(rgb))
            mp_frames.append(mp33)
            ntu_frames.append(ntu25)
            detected.append(found)
    finally:
        capture.release()
        close = getattr(pose, "close", None)
        if callable(close):
            close()
    return (
        np.stack(mp_frames).astype(np.float32),
        np.stack(ntu_frames).astype(np.float32),
        np.asarray(detected, dtype=bool),
    )


def job_id(job: Fit3DJob) -> str:
    return f"{job.subject}__{job.camera}__{job.action}"


def _output_record(path: Path, base_dir: Path) -> dict[str, object]:
    resolved = path.resolve()
    return {
        "path": resolved.relative_to(base_dir.resolve()).as_posix(),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def write_job_marker(
    marker: Path,
    outputs: Iterable[Path],
    rows: list[dict[str, object]],
    base_dir: Path,
    metadata: Mapping[str, object],
) -> None:
    records = [_output_record(Path(path), base_dir) for path in outputs]
    atomic_write_json(
        marker,
        {
            "status": "complete",
            "metadata": dict(metadata),
            "outputs": records,
            "manifest_rows": rows,
        },
    )


def load_marker_rows(marker: Path) -> list[dict[str, object]]:
    payload = json.loads(marker.read_text(encoding="utf-8"))
    rows = payload["manifest_rows"]
    if not isinstance(rows, list):
        raise ValueError(f"Invalid manifest rows in marker: {marker}")
    return rows


Extractor = Callable[
    [Path, int, PairwiseConfig],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]


def runtime_metadata() -> dict[str, str]:
    import cv2
    import mediapipe as mp

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "mediapipe": mp.__version__,
        "opencv": cv2.__version__,
    }


def process_job(
    job: Fit3DJob,
    config: PairwiseConfig,
    output_root: Path,
    extractor: Extractor = extract_video,
) -> list[dict[str, object]]:
    marker = output_root / "job_status" / f"{job_id(job)}.complete.json"
    job_metadata = {
        "preprocessing_contract_id": config.preprocessing_contract_id,
    }
    if completion_is_valid(
        marker,
        output_root,
        expected_metadata=job_metadata,
    ):
        return load_marker_rows(marker)

    vicon = load_vicon(job.vicon_path, config)
    mp33, ntu25, detected = extractor(job.video_path, len(vicon), config)
    if mp33.shape != (len(vicon), 33, 4):
        raise AuditError(f"Invalid MediaPipe sequence shape: {mp33.shape}")
    if ntu25.shape != (len(vicon), 3, 25):
        raise AuditError(f"Invalid NTU sequence shape: {ntu25.shape}")
    if detected.shape != (len(vicon),):
        raise AuditError(f"Invalid detection mask shape: {detected.shape}")

    video_hash = sha256_file(job.video_path)
    vicon_hash = sha256_file(job.vicon_path)
    sequence_path = (
        output_root
        / "sequences"
        / job.subject
        / job.camera
        / f"{job.action}.npz"
    )
    atomic_save_npz(
        sequence_path,
        mediapipe33=mp33,
        ntu25=ntu25,
        detected=detected,
    )
    outputs = [sequence_path]
    rows: list[dict[str, object]] = []
    for repetition, (start, end) in enumerate(
        zip(job.boundaries[:-1], job.boundaries[1:])
    ):
        windows = build_phase_windows(
            ntu25[start:end],
            vicon[start:end],
            detected[start:end],
            config,
        )
        window_path = (
            output_root
            / "windows"
            / job.subject
            / job.camera
            / job.action
            / f"rep_{repetition:02d}.npz"
        )
        atomic_save_npz(window_path, **windows)
        outputs.append(window_path)
        for phase_index, phase_start in enumerate(config.phase_starts):
            rows.append(
                {
                    "schema_version": config.schema_version,
                    "split": job.logical_split,
                    "subject": job.subject,
                    "camera": job.camera,
                    "action": job.action,
                    "repetition_index": repetition,
                    "source_start": start,
                    "source_end": end,
                    "phase_index": phase_index,
                    "phase_start_128": phase_start,
                    "is_reference_camera": job.is_reference_camera,
                    "sequence_path": sequence_path.relative_to(output_root).as_posix(),
                    "window_path": window_path.relative_to(output_root).as_posix(),
                    "mediapipe_window_key": "mediapipe_windows",
                    "vicon_window_key": "vicon_windows",
                    "vicon_repetition_key": "vicon_repetition",
                    "detected_window_key": "detected_windows",
                    "video_sha256": video_hash,
                    "vicon_sha256": vicon_hash,
                    "detected_frames": int(
                        windows["detected_windows"][phase_index].sum()
                    ),
                }
            )
    write_job_marker(
        marker,
        outputs,
        rows,
        base_dir=output_root,
        metadata=job_metadata,
    )
    return rows


def _atomic_write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def process_subject(
    root: Path,
    subject: str,
    config: PairwiseConfig,
    output_root: Path,
    cameras: tuple[str, ...] | None = None,
    actions: tuple[str, ...] | None = None,
    max_jobs: int | None = None,
    resume: bool = False,
    extractor: Extractor = extract_video,
) -> dict[str, object]:
    selected_cameras = tuple(cameras or config.cameras)
    selected_actions = tuple(actions or config.actions)
    subject_metadata = {
        "preprocessing_contract_id": config.preprocessing_contract_id,
        "requested_scope_id": config.requested_scope_id(
            subject,
            selected_cameras,
            selected_actions,
        ),
    }
    subject_marker = output_root / "subject.complete.json"
    if resume and completion_is_valid(
        subject_marker,
        output_root,
        expected_metadata=subject_metadata,
    ):
        return {"status": "complete", "subject": subject, "resumed": True}
    subject_marker.unlink(missing_ok=True)
    camera_filter = set(selected_cameras)
    action_filter = set(selected_actions)
    jobs = [
        job
        for job in discover_subject_jobs(root, subject, config)
        if job.camera in camera_filter and job.action in action_filter
    ]
    if max_jobs is not None:
        if max_jobs < 1:
            raise ValueError("max_jobs must be positive")
        jobs = jobs[:max_jobs]
    if not jobs:
        raise ValueError("No Fit3D jobs matched the requested filters")

    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    attempted_jobs = 0
    completed_jobs = 0
    for index, job in enumerate(jobs, start=1):
        attempted_jobs += 1
        print(f"[{index}/{len(jobs)}] START {job_id(job)}", flush=True)
        try:
            rows.extend(process_job(job, config, output_root, extractor))
            completed_jobs += 1
            print(f"[{index}/{len(jobs)}] COMPLETE {job_id(job)}", flush=True)
        except Exception as exc:
            failures.append(
                {
                    "job_id": job_id(job),
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            print(f"[{index}/{len(jobs)}] FAILED {job_id(job)}: {exc}", flush=True)
            break

    rows.sort(
        key=lambda row: (
            row["subject"],
            row["camera"],
            row["action"],
            row["repetition_index"],
            row["phase_index"],
        )
    )
    manifest_path = output_root / "windows_manifest.jsonl"
    failures_path = output_root / "failures.jsonl"
    summary_path = output_root / "summary.json"
    _atomic_write_jsonl(manifest_path, rows)
    _atomic_write_jsonl(failures_path, failures)
    report: dict[str, object] = {
        "status": "failed" if failures else "complete",
        "schema_version": config.schema_version,
        "preprocessing_contract_id": subject_metadata[
            "preprocessing_contract_id"
        ],
        "requested_scope_id": subject_metadata["requested_scope_id"],
        "subject": subject,
        "logical_split": config.logical_split(subject),
        "runtime": runtime_metadata(),
        "mediapipe_config": config.mediapipe,
        "reference_camera": config.reference_camera,
        "candidate_cameras": list(config.cameras),
        "temporal": {
            "resample_frames": config.resample_frames,
            "window_frames": config.window_frames,
            "phase_starts": list(config.phase_starts),
        },
        "selected_jobs": len(jobs),
        "attempted_jobs": attempted_jobs,
        "completed_jobs": completed_jobs,
        "failed_jobs": len(failures),
        "manifest_rows": len(rows),
    }
    atomic_write_json(summary_path, report)
    if failures:
        return report

    data_outputs = sorted(
        path
        for directory in (output_root / "sequences", output_root / "windows")
        if directory.exists()
        for path in directory.rglob("*.npz")
    )
    audit_path = output_root / "audit.json"
    provenance_outputs = [audit_path] if audit_path.is_file() else []
    write_completion_marker(
        subject_marker,
        data_outputs
        + provenance_outputs
        + [manifest_path, failures_path, summary_path],
        output_root,
        metadata=subject_metadata,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--camera", action="append")
    parser.add_argument("--action", action="append")
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    report = process_subject(
        root=args.root,
        subject=args.subject,
        config=config,
        output_root=args.output_root,
        cameras=tuple(args.camera) if args.camera else None,
        actions=tuple(args.action) if args.action else None,
        max_jobs=args.max_jobs,
        resume=args.resume,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
