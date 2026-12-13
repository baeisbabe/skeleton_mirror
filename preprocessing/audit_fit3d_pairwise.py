"""Strict, read-only audit for the approved Fit3D source subset."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from project_paths import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.fit3d_pairwise_config import PairwiseConfig, load_config
from preprocessing.fit3d_pairwise_io import atomic_write_json


@dataclass(frozen=True)
class Fit3DJob:
    logical_split: str
    subject: str
    camera: str
    action: str
    video_path: Path
    vicon_path: Path
    boundaries: tuple[int, ...]
    is_reference_camera: bool


class AuditError(RuntimeError):
    """Raised when Fit3D sources violate the approved preprocessing contract."""


def load_vicon(path: Path, config: PairwiseConfig) -> np.ndarray:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        array = np.asarray(payload[config.vicon["key"]], dtype=np.float32)
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise AuditError(f"Unable to load Vicon file: {path}") from exc
    expected = int(config.vicon["joint_count"])
    if array.ndim != 3 or array.shape[1:] != (expected, 3):
        raise AuditError(f"Invalid Vicon shape {array.shape}: {path}")
    if not np.isfinite(array).all():
        raise AuditError(f"Non-finite Vicon values: {path}")
    return array


def validate_boundaries(boundaries: object, frame_count: int) -> tuple[int, ...]:
    if not isinstance(boundaries, list) or len(boundaries) < 2:
        raise AuditError("Missing valid repetition boundaries")
    try:
        values = tuple(int(value) for value in boundaries)
    except (TypeError, ValueError) as exc:
        raise AuditError("Repetition boundaries must be integers") from exc
    if any(left >= right for left, right in zip(values[:-1], values[1:])):
        raise AuditError("Repetition boundaries are not strictly increasing")
    if values[0] < 0 or values[-1] > frame_count:
        raise AuditError("Repetition boundary is outside Vicon length")
    return values


def _load_annotations(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise AuditError(f"Unable to load repetition annotations: {path}") from exc
    if not isinstance(payload, dict):
        raise AuditError(f"Repetition annotations must be an object: {path}")
    return payload


def _selected_values(
    requested: tuple[str, ...] | None,
    approved: tuple[str, ...],
    label: str,
) -> tuple[str, ...]:
    values = requested or approved
    unknown = sorted(set(values) - set(approved))
    if unknown:
        raise AuditError(f"Unknown {label}: {unknown}")
    return tuple(dict.fromkeys(values))


def discover_subject_jobs(
    root: Path,
    subject: str,
    config: PairwiseConfig,
    cameras: tuple[str, ...] | None = None,
    actions: tuple[str, ...] | None = None,
) -> list[Fit3DJob]:
    logical_split = config.logical_split(subject)
    selected_cameras = _selected_values(cameras, config.cameras, "camera")
    selected_actions = _selected_values(actions, config.actions, "action")
    subject_root = root / config.source_directory / subject
    annotations = _load_annotations(subject_root / "rep_ann.json")
    jobs: list[Fit3DJob] = []
    for action in selected_actions:
        vicon_path = subject_root / "joints3d_25" / f"{action}.json"
        vicon = load_vicon(vicon_path, config)
        boundaries = validate_boundaries(annotations.get(action), len(vicon))
        for camera in selected_cameras:
            video_path = subject_root / "videos" / camera / f"{action}.mp4"
            if not video_path.is_file():
                raise AuditError(f"Missing RGB video: {video_path}")
            jobs.append(
                Fit3DJob(
                    logical_split=logical_split,
                    subject=subject,
                    camera=camera,
                    action=action,
                    video_path=video_path,
                    vicon_path=vicon_path,
                    boundaries=boundaries,
                    is_reference_camera=camera == config.reference_camera,
                )
            )
    return jobs


def audit_subject(
    root: Path,
    subject: str,
    config: PairwiseConfig,
    video_probe: Callable[[Path], int],
    cameras: tuple[str, ...] | None = None,
    actions: tuple[str, ...] | None = None,
) -> dict[str, object]:
    jobs = discover_subject_jobs(
        root,
        subject,
        config,
        cameras=cameras,
        actions=actions,
    )
    vicon_lengths: dict[str, int] = {}
    records: list[dict[str, object]] = []
    total_extra = 0
    for job in jobs:
        if job.action not in vicon_lengths:
            vicon_lengths[job.action] = len(load_vicon(job.vicon_path, config))
        vicon_frames = vicon_lengths[job.action]
        rgb_frames = int(video_probe(job.video_path))
        if rgb_frames < vicon_frames:
            raise AuditError(
                f"RGB shorter than Vicon: {job.video_path} "
                f"({rgb_frames} < {vicon_frames})"
            )
        extra = rgb_frames - vicon_frames
        total_extra += extra
        records.append(
            {
                "action": job.action,
                "camera": job.camera,
                "is_reference_camera": job.is_reference_camera,
                "rgb_frames": rgb_frames,
                "vicon_frames": vicon_frames,
                "rgb_extra_frames": extra,
                "repetition_count": len(job.boundaries) - 1,
            }
        )
    return {
        "status": "complete",
        "schema_version": config.schema_version,
        "subject": subject,
        "logical_split": config.logical_split(subject),
        "job_count": len(jobs),
        "rgb_extra_frames": total_extra,
        "jobs": records,
    }


def probe_video(path: Path) -> int:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise AuditError(f"Unable to open RGB video: {path}")
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frames <= 0:
            raise AuditError(f"Invalid RGB frame count: {path}")
        return frames
    finally:
        capture.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--camera", action="append")
    parser.add_argument("--action", action="append")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    report = audit_subject(
        args.root,
        args.subject,
        config,
        probe_video,
        cameras=tuple(args.camera) if args.camera else None,
        actions=tuple(args.action) if args.action else None,
    )
    atomic_write_json(args.output, report)
    print(
        f"AUDIT OK subject={args.subject} jobs={report['job_count']} "
        f"rgb_extra_frames={report['rgb_extra_frames']} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
