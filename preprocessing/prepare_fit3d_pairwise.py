"""Prepare resumable Fit3D Pairwise artifacts from the local raw dataset."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from project_paths import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.audit_fit3d_pairwise import _selected_values
from preprocessing.fit3d_pairwise_config import PairwiseConfig, load_config
from preprocessing.fit3d_pairwise_io import atomic_write_json, completion_is_valid


@dataclass(frozen=True)
class RuntimeInfo:
    python: str
    numpy: str
    jax: str
    mediapipe: str
    opencv: str
    protobuf: str
    pose_available: bool
    tensorflow_available: bool


@dataclass(frozen=True)
class SubjectPlan:
    subject: str
    cameras: tuple[str, ...]
    actions: tuple[str, ...]
    max_jobs: int | None


def current_runtime() -> RuntimeInfo:
    import mediapipe as mp

    return RuntimeInfo(
        python=platform.python_version(),
        numpy=metadata.version("numpy"),
        jax=metadata.version("jax"),
        mediapipe=metadata.version("mediapipe"),
        opencv=metadata.version("opencv-contrib-python"),
        protobuf=metadata.version("protobuf"),
        pose_available=bool(hasattr(mp.solutions.pose, "Pose")),
        tensorflow_available=importlib.util.find_spec("tensorflow") is not None,
    )


def validate_runtime(info: RuntimeInfo) -> None:
    expected = {
        "numpy": "1.26.4",
        "jax": "0.4.35",
        "mediapipe": "0.10.20",
        "opencv": "4.10.0.84",
        "protobuf": "4.25.8",
    }
    actual = {
        "numpy": info.numpy,
        "jax": info.jax,
        "mediapipe": info.mediapipe,
        "opencv": info.opencv,
        "protobuf": info.protobuf,
    }
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"Python 3.12 is required, got {info.python}")
    if actual != expected:
        raise RuntimeError(f"Pinned runtime mismatch: expected={expected} actual={actual}")
    if not info.pose_available:
        raise RuntimeError("MediaPipe mp.solutions.pose.Pose is unavailable")
    if info.tensorflow_available:
        raise RuntimeError("TensorFlow must not leak into the isolated environment")


def build_subject_plan(
    subject: str,
    smoke: bool = False,
    config: PairwiseConfig | None = None,
    cameras: tuple[str, ...] | None = None,
    actions: tuple[str, ...] | None = None,
) -> SubjectPlan:
    resolved_config = config or load_config(
        REPO_ROOT / "configs" / "fit3d_pairwise_full_all4.json"
    )
    resolved_config.logical_split(subject)
    selected_cameras = _selected_values(cameras, resolved_config.cameras, "camera")
    selected_actions = _selected_values(actions, resolved_config.actions, "action")
    if smoke:
        return SubjectPlan(subject, ("65906101",), ("squat",), 1)
    return SubjectPlan(
        subject,
        selected_cameras,
        selected_actions,
        None,
    )


def destination_for(
    artifacts_root: Path,
    subject: str,
    smoke: bool,
) -> Path:
    group = "smoke" if smoke else "subjects"
    return artifacts_root / group / subject


def build_subject_commands(
    root: Path,
    output_root: Path,
    plan: SubjectPlan,
    config_path: Path,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    audit_command = [
        sys.executable,
        "-m",
        "preprocessing.audit_fit3d_pairwise",
        "--root",
        str(root),
        "--config",
        str(config_path),
        "--subject",
        plan.subject,
        "--output",
        str(output_root / "audit.json"),
    ]
    builder: list[str] = [
        sys.executable,
        "-m",
        "preprocessing.build_fit3d_pairwise_windows",
        "--root",
        str(root),
        "--config",
        str(config_path),
        "--subject",
        plan.subject,
        "--output-root",
        str(output_root),
        "--resume",
    ]
    for camera in plan.cameras:
        audit_command.extend(("--camera", camera))
        builder.extend(("--camera", camera))
    for action in plan.actions:
        audit_command.extend(("--action", action))
        builder.extend(("--action", action))
    if plan.max_jobs is not None:
        builder.extend(("--max-jobs", str(plan.max_jobs)))
    return tuple(audit_command), tuple(builder)


def run_checked(command: Iterable[object], cwd: Path) -> None:
    values = [str(value) for value in command]
    print("RUN " + " ".join(values), flush=True)
    subprocess.run(values, cwd=cwd, check=True)


def write_subject_status(
    path: Path,
    status: str,
    **details: object,
) -> None:
    atomic_write_json(path, {"status": status, **details})


def run_subject(
    root: Path,
    artifacts_root: Path,
    plan: SubjectPlan,
    smoke: bool,
    config: PairwiseConfig,
    config_path: Path,
) -> dict[str, object]:
    destination = destination_for(artifacts_root, plan.subject, smoke)
    status_name = f"smoke_{plan.subject}.json" if smoke else f"{plan.subject}.json"
    status_path = artifacts_root / "status" / status_name
    marker = destination / "subject.complete.json"
    expected_metadata = {
        "preprocessing_contract_id": config.preprocessing_contract_id,
        "requested_scope_id": config.requested_scope_id(
            plan.subject,
            plan.cameras,
            plan.actions,
        ),
    }
    if completion_is_valid(
        marker,
        destination,
        expected_metadata=expected_metadata,
    ):
        write_subject_status(
            status_path,
            "complete",
            subject=plan.subject,
            resumed=True,
        )
        print(f"SKIP subject={plan.subject} verified local artifact", flush=True)
        return {"status": "complete", "subject": plan.subject, "resumed": True}

    destination.mkdir(parents=True, exist_ok=True)
    commands = build_subject_commands(root, destination, plan, config_path)
    for command in commands:
        run_checked(command, REPO_ROOT)
    if not completion_is_valid(
        marker,
        destination,
        expected_metadata=expected_metadata,
    ):
        raise RuntimeError(f"Invalid subject outputs: {destination}")
    write_subject_status(
        status_path,
        "complete",
        subject=plan.subject,
        resumed=False,
    )
    return {"status": "complete", "subject": plan.subject, "resumed": False}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/fit3d_pairwise_full_all4.json"),
    )
    parser.add_argument("--camera", action="append")
    parser.add_argument("--action", action="append")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--all-subjects", action="store_true")
    modes.add_argument("--subject")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    config_path = config_path.resolve()
    config = load_config(config_path)
    if args.smoke:
        subjects = ("s03",)
    elif args.all_subjects:
        subjects = config.all_subjects
    else:
        subjects = (args.subject,)
    requested_cameras = tuple(args.camera) if args.camera else None
    requested_actions = tuple(args.action) if args.action else None
    plans = [
        build_subject_plan(
            subject,
            args.smoke,
            config,
            requested_cameras,
            requested_actions,
        )
        for subject in subjects
    ]
    root = args.root.resolve()
    artifacts_root = args.artifacts_root.resolve()

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry-run",
                    "root": str(root),
                    "artifacts_root": str(artifacts_root),
                    "subjects": list(subjects),
                    "plans": [
                        {
                            "subject": plan.subject,
                            "cameras": list(plan.cameras),
                            "actions": list(plan.actions),
                            "max_jobs": plan.max_jobs,
                            "commands": [
                                list(command)
                                for command in build_subject_commands(
                                    root,
                                    destination_for(
                                        artifacts_root,
                                        plan.subject,
                                        args.smoke,
                                    ),
                                    plan,
                                    config_path,
                                )
                            ],
                        }
                        for plan in plans
                    ],
                    "total_jobs": sum(
                        len(plan.cameras) * len(plan.actions)
                        for plan in plans
                    ),
                },
                indent=2,
            )
        )
        return 0

    validate_runtime(current_runtime())
    if not root.is_dir():
        raise FileNotFoundError(f"Fit3D root not found: {root}")
    artifacts_root.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, object]] = []
    for plan in plans:
        try:
            reports.append(
                run_subject(
                    root,
                    artifacts_root,
                    plan,
                    args.smoke,
                    config,
                    config_path,
                )
            )
        except Exception as exc:
            status_name = (
                f"smoke_{plan.subject}.json" if args.smoke else f"{plan.subject}.json"
            )
            details: dict[str, object] = {
                "subject": plan.subject,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }
            if isinstance(exc, subprocess.CalledProcessError):
                details["command"] = [str(value) for value in exc.cmd]
            write_subject_status(
                artifacts_root / "status" / status_name,
                "failed",
                **details,
            )
            raise
    print(json.dumps({"status": "complete", "subjects": reports}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
