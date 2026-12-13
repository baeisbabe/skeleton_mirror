"""Build train-only native-Vicon proxy calibration artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from project_paths import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.fit3d_artifact_layout import (
    ArtifactLayout,
    add_source_root_argument,
    layout_from_cli,
    resolve_layout,
)
from preprocessing.fit3d_pairwise_config import PairwiseConfig, load_config
from preprocessing.fit3d_pairwise_io import (
    atomic_write_json,
    completion_is_valid,
    sha256_file,
)
from preprocessing.proxy_geometry import (
    WEIGHTS,
    component_distances,
    fit_calibration,
)


CALIBRATION_SCHEMA_VERSION = "fit3d_proxy_calibration_v1"
REQUIRED_PREPROCESS_OUTPUTS = (
    "metadata/fit3d_data_quality.json",
    "metadata/fit3d_pairwise_subject_split.json",
    "metadata/fit3d_pairwise_audit.json",
    "metadata/fit3d_windows_manifest.jsonl",
)


def group_train_rows(
    rows: list[dict[str, object]],
    reference_camera: str | None = None,
) -> dict[tuple[str, int], list[dict[str, object]]]:
    """Group train rows by action/phase, optionally on one reference camera."""

    grouped: dict[tuple[str, int], list[dict[str, object]]] = {}
    for row in rows:
        try:
            split = str(row["split"])
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Manifest row is missing split: {exc}") from exc
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split in calibration manifest: {split}")
        if split != "train":
            continue
        if reference_camera is not None:
            try:
                camera = str(row["camera"])
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Train calibration row is missing camera: {exc}") from exc
            if camera != reference_camera:
                continue
        try:
            action = str(row["action"])
            phase_index = int(row["phase_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid train action/phase_index: {exc}") from exc
        grouped.setdefault((action, phase_index), []).append(row)
    return grouped


def _load_json_object(path: Path, label: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {label}: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid {label}: expected a JSON object")
    return payload


def _resolved_within(root: Path, relative: object, label: str) -> Path:
    root_resolved = root.resolve()
    try:
        resolved = (root_resolved / str(relative)).resolve()
        resolved.relative_to(root_resolved)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{label} outside {root.name or 'artifact'} root: {relative}") from exc
    return resolved


def _require_preprocess_gate(
    artifacts_root: Path,
    config: PairwiseConfig,
) -> tuple[Path, dict[str, object]]:
    metadata_root = artifacts_root / "metadata"
    marker = metadata_root / "preprocess.complete.json"
    expected_metadata = {
        "preprocessing_contract_id": config.preprocessing_contract_id,
    }
    if not completion_is_valid(
        marker,
        artifacts_root,
        expected_metadata=expected_metadata,
    ):
        raise ValueError(
            "Invalid preprocess completion marker, contract, or output hash"
        )

    marker_payload = _load_json_object(marker, "preprocess completion marker")
    try:
        marker_outputs = {
            _resolved_within(artifacts_root, record["path"], "preprocess output")
            for record in marker_payload["outputs"]
        }
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid preprocess completion marker outputs: {exc}") from exc
    required_outputs = {
        (artifacts_root / relative).resolve()
        for relative in REQUIRED_PREPROCESS_OUTPUTS
    }
    if not required_outputs.issubset(marker_outputs):
        raise ValueError("Preprocess completion marker omits required quality outputs")

    quality_path = metadata_root / "fit3d_data_quality.json"
    quality = _load_json_object(quality_path, "quality report")
    if quality.get("status") != "complete":
        raise ValueError("Fit3D quality report is not complete")
    if quality.get("preprocessing_contract_id") != config.preprocessing_contract_id:
        raise ValueError("Fit3D quality report preprocessing contract mismatch")
    expected = dict(config.pilot_expectations)
    if quality.get("expected") != expected or quality.get("actual") != expected:
        raise ValueError("Fit3D quality report expected/actual scope mismatch")
    if quality.get("errors") != [] or quality.get("incomplete_detection_windows") != 0:
        raise ValueError("Fit3D quality report contains errors or incomplete detections")

    audit = _load_json_object(
        metadata_root / "fit3d_pairwise_audit.json",
        "aggregate audit",
    )
    if audit.get("status") != "complete":
        raise ValueError("Fit3D aggregate audit is not complete")
    audit_subjects = audit.get("subjects")
    if not isinstance(audit_subjects, list) or {
        item.get("subject")
        for item in audit_subjects
        if isinstance(item, dict) and item.get("status") == "complete"
    } != set(config.all_subjects) or len(audit_subjects) != len(config.all_subjects):
        raise ValueError("Fit3D aggregate audit subjects are incomplete or invalid")

    split_payload = _load_json_object(
        metadata_root / "fit3d_pairwise_subject_split.json",
        "subject split",
    )
    expected_split = {
        "train": list(config.train_subjects),
        "validation": list(config.validation_subjects),
        "test": list(config.test_subjects),
    }
    if split_payload != expected_split:
        raise ValueError("Fit3D subject split differs from the fixed configured scope")
    return metadata_root / "fit3d_windows_manifest.jsonl", marker_payload


def _load_manifest(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Unable to read calibration manifest: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid calibration manifest JSON at line {line_number}: {exc}"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(
                f"Invalid calibration manifest row at line {line_number}"
            )
        rows.append(row)
    if not rows:
        raise ValueError("Calibration manifest contains no rows")
    return rows


def _subject_marker_outputs(
    artifacts_root: Path,
    subject: str,
    config: PairwiseConfig,
) -> set[Path]:
    subject_root = (artifacts_root / "subjects" / subject).resolve()
    expected_metadata = {
        "preprocessing_contract_id": config.preprocessing_contract_id,
        "requested_scope_id": config.requested_scope_id(
            subject,
            config.cameras,
            config.actions,
        ),
    }
    marker = subject_root / "subject.complete.json"
    if not completion_is_valid(
        marker,
        subject_root,
        expected_metadata=expected_metadata,
    ):
        raise ValueError(
            f"Invalid subject completion marker, scope, or output hash: {subject}"
        )
    payload = _load_json_object(marker, "subject completion marker")
    try:
        return {
            _resolved_within(subject_root, record["path"], "subject output")
            for record in payload["outputs"]
        }
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid subject completion marker outputs: {subject}: {exc}") from exc


def _validate_rows(
    rows: list[dict[str, object]],
    artifacts_root: Path,
    config: PairwiseConfig,
    source_config: PairwiseConfig | None = None,
) -> None:
    """Check row roles against ``config`` and subject markers against ``source_config``.

    ``artifacts_root`` is the root holding subjects/ (the source root in a fold layout).
    """
    source_config = source_config or config
    validated_outputs: dict[str, set[Path]] = {}
    identities: set[tuple[str, str, str, int, int]] = set()
    allowed_phases = set(range(len(config.phase_starts)))
    artifacts_resolved = artifacts_root.resolve()

    for row in rows:
        if row.get("schema_version") != config.schema_version:
            raise ValueError("Manifest schema_version mismatch")
        try:
            subject = str(row["subject"])
            split = str(row["split"])
            camera = str(row["camera"])
            action = str(row["action"])
            repetition = int(row["repetition_index"])
            phase = int(row["phase_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid manifest identity: {exc}") from exc
        if subject not in config.all_subjects:
            raise ValueError(f"Subject outside configured scope: {subject}")
        expected_split = config.logical_split(subject)
        if split != expected_split:
            raise ValueError(
                f"Manifest split mismatch for {subject}: {split} != {expected_split}"
            )
        if camera not in config.cameras:
            raise ValueError(f"Manifest camera outside configured scope: {camera}")
        if action not in config.actions:
            raise ValueError(f"Manifest action outside configured scope: {action}")
        if phase not in allowed_phases:
            raise ValueError(f"Manifest phase_index outside configured scope: {phase}")
        if repetition < 0:
            raise ValueError(f"Manifest repetition_index must be non-negative: {repetition}")

        identity = (subject, camera, action, repetition, phase)
        if identity in identities:
            raise ValueError(f"Duplicate calibration manifest identity: {identity}")
        identities.add(identity)

        expected_subject_root = (artifacts_resolved / "subjects" / subject).resolve()
        subject_root = _resolved_within(
            artifacts_resolved,
            row.get("artifact_subject_root"),
            "artifact subject",
        )
        if subject_root != expected_subject_root:
            raise ValueError(
                f"Manifest subject root mismatch for {subject}: {subject_root}"
            )
        try:
            window_path = (subject_root / str(row["window_path"])).resolve()
            window_path.relative_to(subject_root)
        except (KeyError, OSError, ValueError) as exc:
            raise ValueError(
                f"Manifest window_path outside subject root: {row.get('window_path')}"
            ) from exc

        if subject not in validated_outputs:
            validated_outputs[subject] = _subject_marker_outputs(
                artifacts_resolved,
                subject,
                source_config,
            )
        if window_path not in validated_outputs[subject]:
            raise ValueError(
                f"Manifest window_path is not a hash-validated subject output: {window_path}"
            )
        if not str(row.get("vicon_window_key", "")):
            raise ValueError("Manifest row is missing vicon_window_key")

    if config.pilot_expectations and len(rows) != config.pilot_expectations["windows"]:
        raise ValueError("Calibration manifest scope window count mismatch")
    if {str(row["subject"]) for row in rows} != set(config.all_subjects):
        raise ValueError("Calibration manifest scope is missing subjects")
    if {str(row["action"]) for row in rows} != set(config.actions):
        raise ValueError("Calibration manifest scope is missing actions")
    if {int(row["phase_index"]) for row in rows} != allowed_phases:
        raise ValueError("Calibration manifest scope is missing phases")


def load_vicon_phase(
    artifacts_root: Path,
    row: dict[str, object],
) -> np.ndarray:
    """Load one native-Vicon phase using only contained manifest paths."""

    artifacts_resolved = Path(artifacts_root).resolve()
    subject_root = _resolved_within(
        artifacts_resolved,
        row.get("artifact_subject_root"),
        "artifact subject",
    )
    try:
        window_path = (subject_root / str(row["window_path"])).resolve()
        window_path.relative_to(subject_root)
    except (KeyError, OSError, ValueError) as exc:
        raise ValueError(
            f"Manifest window_path outside subject root: {row.get('window_path')}"
        ) from exc
    try:
        key = str(row["vicon_window_key"])
        phase = int(row["phase_index"])
        with np.load(window_path, allow_pickle=False) as payload:
            values = np.asarray(payload[key])
        result = np.asarray(values[phase], dtype=np.float64)
    except (KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"Invalid native Vicon phase payload: {window_path}: {exc}") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"Native Vicon phase contains non-finite values: {window_path}")
    return result


def build_train_calibration(
    artifacts_root: Path,
    config: PairwiseConfig,
    *,
    layout: ArtifactLayout | None = None,
) -> dict[str, object]:
    """Fit and atomically publish train-only same-action/same-phase scales."""

    layout = resolve_layout(artifacts_root, config, layout)
    source_root = layout.source_root
    manifest_path = layout.gate(config)
    rows = _load_manifest(manifest_path)
    _validate_rows(rows, source_root, config, layout.source_config)
    grouped = group_train_rows(rows, reference_camera=config.reference_camera)
    expected_groups = {
        (action, phase)
        for action in config.actions
        for phase in range(len(config.phase_starts))
    }
    if set(grouped) != expected_groups or any(
        len(candidates) < 2 for candidates in grouped.values()
    ):
        raise ValueError(
            "Each train action-phase calibration group requires at least two candidates"
        )

    raw_records: list[dict[str, float]] = []
    pair_counts: dict[str, int] = {}
    for action, phase in sorted(grouped):
        candidates = sorted(
            grouped[(action, phase)],
            key=lambda row: (
                str(row["subject"]),
                int(row["repetition_index"]),
                str(row["camera"]),
                str(row["window_path"]),
            ),
        )
        loaded = [
            (row, load_vicon_phase(source_root, row))
            for row in candidates
        ]
        count = 0
        for (_, left_window), (_, right_window) in combinations(loaded, 2):
            raw_records.append(
                component_distances(left_window, right_window, config.vicon)
            )
            count += 1
        pair_counts[f"{action}:{phase}"] = count

    scales = fit_calibration(raw_records)
    output: dict[str, object] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "status": "complete",
        "source_split": "train",
        "excluded_splits": ["validation", "test"],
        "pair_contract": "same_action_same_phase_unordered",
        "distance_pair_count": len(raw_records),
        "pair_counts_by_action_phase": pair_counts,
        "scales": scales,
        "weights": dict(WEIGHTS),
        "train_subjects": list(config.train_subjects),
        "actions": list(config.actions),
        "phases": list(range(len(config.phase_starts))),
        "manifest_sha256": sha256_file(manifest_path),
        "preprocessing_contract_id": config.preprocessing_contract_id,
    }
    atomic_write_json(
        layout.metadata_root / "fit3d_proxy_calibration.json",
        output,
    )
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    add_source_root_argument(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config, layout = layout_from_cli(args.artifacts_root, args.config, args.source_root)
    output = build_train_calibration(args.artifacts_root, config, layout=layout)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
