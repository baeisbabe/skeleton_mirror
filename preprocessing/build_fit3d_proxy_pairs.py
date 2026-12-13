"""Build deterministic same/cross-action Fit3D proxy-pair artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from project_paths import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.fit3d_pairwise_config import PairwiseConfig, load_config
from preprocessing.fit3d_pairwise_io import (
    atomic_write_json,
    completion_is_valid,
    sha256_file,
)
from preprocessing.select_fit3d_action_medoids import (
    MEDOID_SCHEMA_VERSION,
    PHASES,
    _validate_calibration,
)
from preprocessing.fit3d_artifact_layout import (
    ArtifactLayout,
    add_source_root_argument,
    layout_from_cli,
    resolve_layout,
)
from preprocessing.proxy_calibration import (
    CALIBRATION_SCHEMA_VERSION,
    _load_json_object,
    _load_manifest,
    _require_preprocess_gate,
    _resolved_within,
    _validate_rows,
    load_vicon_phase,
)
from preprocessing.proxy_geometry import component_distances, score_components


PAIR_SCHEMA_VERSION = "fit3d_proxy_pairs_v1"
PAIR_FIELDS = (
    "pair_id", "split", "pair_type",
    "reference_split", "candidate_split",
    "reference_action", "candidate_action",
    "reference_subject", "candidate_subject",
    "reference_repetition", "candidate_repetition",
    "reference_phase", "candidate_phase",
    "reference_subject_root", "candidate_subject_root",
    "reference_window_path", "candidate_window_path",
    "reference_window_key", "candidate_window_key",
    "d_pos_raw", "d_bone_raw", "d_angle_raw", "d_vel_raw",
    "d_pos_normalized", "d_bone_normalized",
    "d_angle_normalized", "d_vel_normalized",
    "d_total", "proxy_score",
)
PAIR_TYPES = ("same_action", "cross_action")
SPLITS = ("train", "validation", "test")
INPUT_FINGERPRINT_FIELDS = (
    "preprocessing_contract_id",
    "manifest_sha256",
    "calibration_sha256",
    "medoid_sha256",
    "preprocess_marker_sha256",
    "seed",
)
PAIR_METADATA_FIELDS = {
    "schema_version",
    "status",
    "seed",
    "preprocessing_contract_id",
    "pair_fields",
    "pair_count",
    "counts_by_split",
    "counts_by_type",
    "counts_by_split_type",
    "manifest_sha256",
    "calibration_sha256",
    "medoid_sha256",
    "preprocess_marker_sha256",
    "pair_csv_sha256",
}
CALIBRATION_FIELDS = {
    "schema_version",
    "status",
    "source_split",
    "excluded_splits",
    "pair_contract",
    "distance_pair_count",
    "pair_counts_by_action_phase",
    "scales",
    "weights",
    "train_subjects",
    "actions",
    "phases",
    "manifest_sha256",
    "preprocessing_contract_id",
}
MEDOID_FIELDS = {
    "schema_version",
    "status",
    "source_split",
    "excluded_splits",
    "reference_type",
    "train_subjects",
    "configured_actions",
    "phases",
    "preprocessing_contract_id",
    "manifest_sha256",
    "calibration_schema_version",
    "calibration_sha256",
    "actions",
}
MEDOID_ACTION_FIELDS = {
    "reference_type",
    "split",
    "subject_id",
    "camera",
    "action",
    "repetition_index",
    "mean_distance",
    "window_path",
    "artifact_subject_root",
    "vicon_repetition_key",
    "phase_windows",
}
MEDOID_PHASE_FIELDS = {
    "window_path",
    "vicon_repetition_key",
    "phase_index",
}


def _pair_identity(meta: Mapping[str, object], label: str) -> dict[str, object]:
    try:
        split = str(meta["split"])
        action = str(meta["action"])
        subject_value = (
            meta["subject"] if "subject" in meta else meta["subject_id"]
        )
        subject = str(subject_value)
        repetition = int(meta["repetition_index"])
        phase = int(meta["phase_index"])
        subject_root = str(meta["artifact_subject_root"])
        window_path = str(meta["window_path"])
        window_key = str(meta["mediapipe_window_key"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label} pair identity: {exc}") from exc
    if split not in SPLITS:
        raise ValueError(f"Invalid {label} pair split: {split}")
    if not action or not subject or not subject_root or not window_path or not window_key:
        raise ValueError(f"Invalid empty {label} pair identity field")
    if repetition < 0 or phase not in PHASES:
        raise ValueError(f"Invalid {label} repetition or phase")
    return {
        "split": split,
        "action": action,
        "subject": subject,
        "repetition": repetition,
        "phase": phase,
        "subject_root": subject_root,
        "window_path": window_path,
        "window_key": window_key,
    }


def _canonical_pair_id(
    pair_type: str,
    reference: Mapping[str, object],
    candidate: Mapping[str, object],
) -> str:
    encoded = json.dumps(
        {
            "pair_type": pair_type,
            "reference": dict(reference),
            "candidate": dict(candidate),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def make_pair_row(
    reference_meta: Mapping[str, object],
    candidate_meta: Mapping[str, object],
    reference_vicon: np.ndarray,
    candidate_vicon: np.ndarray,
    calibration: Mapping[str, float],
    schema: Mapping[str, object],
    pair_type: str,
) -> dict[str, object]:
    """Create one exact-schema proxy row from native-Vicon geometry."""

    if pair_type not in PAIR_TYPES:
        raise ValueError(f"Unknown Fit3D pair_type: {pair_type}")
    reference = _pair_identity(reference_meta, "reference")
    candidate = _pair_identity(candidate_meta, "candidate")
    if reference["split"] != "train":
        raise ValueError("Fit3D pair reference split must be train")
    if reference["phase"] != candidate["phase"]:
        raise ValueError("Fit3D pair reference/candidate phase mismatch")
    if pair_type == "same_action" and reference["action"] != candidate["action"]:
        raise ValueError("Fit3D same-action pair actions differ")
    if pair_type == "cross_action" and reference["action"] == candidate["action"]:
        raise ValueError("Fit3D cross-action pair actions are equal")

    geometry = score_components(
        component_distances(reference_vicon, candidate_vicon, schema),
        calibration,
    )
    values: dict[str, object] = {
        "pair_id": _canonical_pair_id(pair_type, reference, candidate),
        "split": candidate["split"],
        "pair_type": pair_type,
        "reference_split": reference["split"],
        "candidate_split": candidate["split"],
        "reference_action": reference["action"],
        "candidate_action": candidate["action"],
        "reference_subject": reference["subject"],
        "candidate_subject": candidate["subject"],
        "reference_repetition": reference["repetition"],
        "candidate_repetition": candidate["repetition"],
        "reference_phase": reference["phase"],
        "candidate_phase": candidate["phase"],
        "reference_subject_root": reference["subject_root"],
        "candidate_subject_root": candidate["subject_root"],
        "reference_window_path": reference["window_path"],
        "candidate_window_path": candidate["window_path"],
        "reference_window_key": reference["window_key"],
        "candidate_window_key": candidate["window_key"],
        **geometry,
    }
    if set(values) != set(PAIR_FIELDS):
        raise ValueError("Fit3D pair row fields differ from PAIR_FIELDS")
    return {field: values[field] for field in PAIR_FIELDS}


def select_cross_candidates(
    same_rows: list[dict[str, object]],
    actions: tuple[str, ...],
    seed: int,
) -> list[tuple[dict[str, object], str]]:
    """Select the fixed per-split 20%-of-final cross-action candidates."""

    rng = np.random.default_rng(seed)
    selected: list[tuple[dict[str, object], str]] = []
    for split in SPLITS:
        group = [row for row in same_rows if row["split"] == split]
        count = round(len(group) * 0.20 / 0.80)
        indices = rng.choice(len(group), size=count, replace=False)
        for index in sorted(int(value) for value in indices):
            candidate = group[index]
            other_actions = sorted(
                set(actions) - {str(candidate["candidate_action"])}
            )
            if not other_actions:
                raise ValueError("Cross-action sampling requires another action")
            reference_action = str(rng.choice(other_actions))
            selected.append((candidate, reference_action))
    return selected


def _validate_model_phase(
    artifacts_root: Path,
    row: Mapping[str, object],
    cache: dict[tuple[Path, str], np.ndarray],
) -> None:
    subject = str(row.get("subject", ""))
    expected_subject_root = (artifacts_root / "subjects" / subject).resolve()
    subject_root = _resolved_within(
        artifacts_root,
        row.get("artifact_subject_root"),
        "artifact subject",
    )
    if subject_root != expected_subject_root:
        raise ValueError(f"Manifest subject root mismatch for {subject}")
    try:
        path = (subject_root / str(row["window_path"])).resolve()
        path.relative_to(subject_root)
        key = str(row["mediapipe_window_key"])
        phase = int(row["phase_index"])
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid MediaPipe manifest identity: {exc}") from exc
    if not key:
        raise ValueError("Manifest row is missing mediapipe_window_key")
    cache_key = (path, key)
    try:
        if cache_key not in cache:
            with np.load(path, allow_pickle=False) as payload:
                cache[cache_key] = np.asarray(payload[key])
        window = np.asarray(cache[cache_key][phase])
    except (KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"Invalid MediaPipe window payload: {path}: {exc}") from exc
    if window.shape != (3, 64, 25, 1):
        raise ValueError(f"Invalid MediaPipe window shape: {path}: {window.shape}")
    if not np.isfinite(window).all():
        raise ValueError(f"Non-finite MediaPipe window: {path}")


def _validate_medoids(
    medoid_path: Path,
    calibration_path: Path,
    manifest_path: Path,
    rows: list[dict[str, object]],
    config: PairwiseConfig,
) -> dict[tuple[str, int], dict[str, object]]:
    medoids = _load_json_object(medoid_path, "action medoids")
    if set(medoids) != MEDOID_FIELDS:
        raise ValueError("Action medoid fields do not match the exact contract")
    expected_top = {
        "schema_version": MEDOID_SCHEMA_VERSION,
        "status": "complete",
        "source_split": "train",
        "excluded_splits": ["validation", "test"],
        "reference_type": "train_split_vicon_medoid",
        "train_subjects": list(config.train_subjects),
        "configured_actions": list(config.actions),
        "phases": list(PHASES),
        "preprocessing_contract_id": config.preprocessing_contract_id,
        "manifest_sha256": sha256_file(manifest_path),
        "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
        "calibration_sha256": sha256_file(calibration_path),
    }
    for key, expected in expected_top.items():
        if medoids.get(key) != expected:
            raise ValueError(f"Action medoid {key} mismatch")
    actions = medoids.get("actions")
    if not isinstance(actions, dict) or set(actions) != set(config.actions):
        raise ValueError("Action medoids do not exactly cover configured actions")

    lookup: dict[tuple[str, str, str, int, int], list[dict[str, object]]] = {}
    for row in rows:
        identity = (
            str(row["action"]),
            str(row["subject"]),
            str(row["camera"]),
            int(row["repetition_index"]),
            int(row["phase_index"]),
        )
        lookup.setdefault(identity, []).append(row)

    references: dict[tuple[str, int], dict[str, object]] = {}
    for action in config.actions:
        item = actions[action]
        if not isinstance(item, dict):
            raise ValueError(f"Invalid action medoid object: {action}")
        if set(item) != MEDOID_ACTION_FIELDS:
            raise ValueError(f"Action medoid fields mismatch: {action}")
        try:
            subject = str(item["subject_id"])
            camera = str(item["camera"])
            repetition = int(item["repetition_index"])
            window_path = str(item["window_path"])
            subject_root = str(item["artifact_subject_root"])
            repetition_key = str(item["vicon_repetition_key"])
            phase_windows = item["phase_windows"]
            mean_distance = float(item["mean_distance"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid action medoid identity: {action}: {exc}") from exc
        if (
            item.get("reference_type") != "train_split_vicon_medoid"
            or item.get("split") != "train"
            or item.get("action") != action
            or subject not in config.train_subjects
            or config.logical_split(subject) != "train"
            or camera != config.reference_camera
            or repetition < 0
            or not np.isfinite(mean_distance)
            or mean_distance < 0.0
        ):
            raise ValueError(f"Action medoid is not an exact train reference: {action}")
        if not isinstance(phase_windows, dict) or set(phase_windows) != {
            str(phase) for phase in PHASES
        }:
            raise ValueError(f"Action medoid phases mismatch: {action}")
        for phase in PHASES:
            phase_item = phase_windows[str(phase)]
            if not isinstance(phase_item, dict) or (
                set(phase_item) != MEDOID_PHASE_FIELDS
                or
                phase_item.get("window_path") != window_path
                or phase_item.get("vicon_repetition_key") != repetition_key
                or phase_item.get("phase_index") != phase
            ):
                raise ValueError(f"Action medoid phase metadata mismatch: {action}:{phase}")
            matches = lookup.get(
                (action, subject, camera, repetition, phase),
                [],
            )
            if len(matches) != 1:
                raise ValueError(f"Action medoid source manifest mismatch: {action}:{phase}")
            row = matches[0]
            if (
                row.get("split") != "train"
                or str(row.get("artifact_subject_root")) != subject_root
                or str(row.get("window_path")) != window_path
                or str(row.get("vicon_repetition_key")) != repetition_key
            ):
                raise ValueError(f"Action medoid source fields mismatch: {action}:{phase}")
            references[(action, phase)] = row
    return references


def _validate_calibration_counts(
    calibration: dict[str, object],
    rows: list[dict[str, object]],
    config: PairwiseConfig,
) -> None:
    if set(calibration) != CALIBRATION_FIELDS:
        raise ValueError("Proxy calibration fields do not match the exact contract")
    expected_counts: dict[str, int] = {}
    total = 0
    for action in config.actions:
        for phase in PHASES:
            count = sum(
                row["split"] == "train"
                and row["camera"] == config.reference_camera
                and row["action"] == action
                and int(row["phase_index"]) == phase
                for row in rows
            )
            pair_count = count * (count - 1) // 2
            expected_counts[f"{action}:{phase}"] = pair_count
            total += pair_count
    if calibration.get("pair_counts_by_action_phase") != expected_counts:
        raise ValueError("Proxy calibration pair counts mismatch")
    if calibration.get("distance_pair_count") != total:
        raise ValueError("Proxy calibration distance pair count mismatch")


def _pair_csv_bytes(rows: list[dict[str, object]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=PAIR_FIELDS,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _write_pair_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    try:
        partial.write_bytes(_pair_csv_bytes(rows))
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _counts(rows: list[dict[str, object]]) -> tuple[
    dict[str, int],
    dict[str, int],
    dict[str, dict[str, int]],
]:
    by_split = {
        split: sum(str(row["split"]) == split for row in rows)
        for split in SPLITS
    }
    by_type = {
        pair_type: sum(str(row["pair_type"]) == pair_type for row in rows)
        for pair_type in PAIR_TYPES
    }
    by_split_type = {
        split: {
            pair_type: sum(
                str(row["split"]) == split
                and str(row["pair_type"]) == pair_type
                for row in rows
            )
            for pair_type in PAIR_TYPES
        }
        for split in SPLITS
    }
    return by_split, by_type, by_split_type


def _input_fingerprints(
    config: PairwiseConfig,
    seed: int,
    manifest_path: Path,
    calibration_path: Path,
    medoid_path: Path,
    preprocess_marker_path: Path,
) -> dict[str, object]:
    """Hash every immutable input before pair outputs can be touched."""

    try:
        return {
            "preprocessing_contract_id": config.preprocessing_contract_id,
            "manifest_sha256": sha256_file(manifest_path),
            "calibration_sha256": sha256_file(calibration_path),
            "medoid_sha256": sha256_file(medoid_path),
            "preprocess_marker_sha256": sha256_file(preprocess_marker_path),
            "seed": seed,
        }
    except OSError as exc:
        raise ValueError(f"Fit3D pair input fingerprint failed: {exc}") from exc


def _validate_pair_csv(
    csv_path: Path,
    metadata: Mapping[str, object],
) -> None:
    """Validate the complete immutable CSV contract without rewriting it."""

    try:
        with csv_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != PAIR_FIELDS:
                raise ValueError("Fit3D pair CSV fields differ from PAIR_FIELDS")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ValueError(f"Invalid existing Fit3D pair CSV: {exc}") from exc

    if len(rows) != metadata.get("pair_count"):
        raise ValueError("Existing Fit3D pair CSV count mismatch")
    if len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError("Existing Fit3D pair CSV has duplicate pair_id values")

    numeric_fields = PAIR_FIELDS[19:]
    for row in rows:
        try:
            split = row["split"]
            pair_type = row["pair_type"]
            reference_phase = int(row["reference_phase"])
            candidate_phase = int(row["candidate_phase"])
            values = [float(row[field]) for field in numeric_fields]
            repetition_values = (
                int(row["reference_repetition"]),
                int(row["candidate_repetition"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid existing Fit3D pair CSV row: {exc}") from exc
        if (
            split not in SPLITS
            or pair_type not in PAIR_TYPES
            or row["candidate_split"] != split
            or row["reference_split"] != "train"
            or reference_phase != candidate_phase
            or reference_phase not in PHASES
            or min(repetition_values) < 0
            or not np.isfinite(values).all()
            or any(value < 0.0 for value in values[:-1])
            or not 0.0 < values[-1] <= 1.0
        ):
            raise ValueError("Existing Fit3D pair CSV invariant mismatch")
        same_action = row["reference_action"] == row["candidate_action"]
        if (pair_type == "same_action") != same_action:
            raise ValueError("Existing Fit3D pair CSV action/type mismatch")
        reference = {
            "split": row["reference_split"],
            "action": row["reference_action"],
            "subject": row["reference_subject"],
            "repetition": repetition_values[0],
            "phase": reference_phase,
            "subject_root": row["reference_subject_root"],
            "window_path": row["reference_window_path"],
            "window_key": row["reference_window_key"],
        }
        candidate = {
            "split": row["candidate_split"],
            "action": row["candidate_action"],
            "subject": row["candidate_subject"],
            "repetition": repetition_values[1],
            "phase": candidate_phase,
            "subject_root": row["candidate_subject_root"],
            "window_path": row["candidate_window_path"],
            "window_key": row["candidate_window_key"],
        }
        if row["pair_id"] != _canonical_pair_id(pair_type, reference, candidate):
            raise ValueError("Existing Fit3D pair CSV pair_id mismatch")

    by_split, by_type, by_split_type = _counts(rows)
    if (
        metadata.get("counts_by_split") != by_split
        or metadata.get("counts_by_type") != by_type
        or metadata.get("counts_by_split_type") != by_split_type
    ):
        raise ValueError("Existing Fit3D pair CSV aggregate counts mismatch")


def _validate_existing_generation(
    artifacts_root: Path,
    csv_path: Path,
    metadata_path: Path,
    marker_path: Path,
    fingerprints: Mapping[str, object],
) -> dict[str, object]:
    """Fully validate and return one same-input immutable generation."""

    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "Existing Fit3D pair marker is invalid; use a new artifact root"
        ) from exc
    if (
        not isinstance(marker, dict)
        or set(marker) != {"status", "metadata", "outputs"}
        or marker.get("status") != "complete"
        or not isinstance(marker.get("metadata"), dict)
        or set(marker["metadata"]) != set(INPUT_FINGERPRINT_FIELDS)
    ):
        raise ValueError(
            "Existing Fit3D pair marker is invalid; use a new artifact root"
        )
    if marker["metadata"] != dict(fingerprints):
        raise ValueError(
            "Fit3D pair generation is immutable for changed inputs; "
            "use a new artifact root"
        )
    outputs = marker.get("outputs")
    expected_paths = {
        csv_path.relative_to(artifacts_root).as_posix(),
        metadata_path.relative_to(artifacts_root).as_posix(),
    }
    if (
        not isinstance(outputs, list)
        or len(outputs) != 2
        or any(not isinstance(record, dict) for record in outputs)
        or any(set(record) != {"path", "bytes", "sha256"} for record in outputs)
        or any(
            not isinstance(record["path"], str)
            or not isinstance(record["bytes"], int)
            or isinstance(record["bytes"], bool)
            or record["bytes"] < 0
            or not isinstance(record["sha256"], str)
            or len(record["sha256"]) != 64
            for record in outputs
        )
        or {record["path"] for record in outputs} != expected_paths
        or not completion_is_valid(
            marker_path,
            artifacts_root,
            expected_metadata=fingerprints,
        )
    ):
        raise ValueError(
            "Existing Fit3D pair generation is incomplete or invalid; "
            "use a new artifact root"
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid existing Fit3D pair metadata") from exc
    if not isinstance(metadata, dict) or set(metadata) != PAIR_METADATA_FIELDS:
        raise ValueError("Existing Fit3D pair metadata contract mismatch")
    if (
        metadata.get("schema_version") != PAIR_SCHEMA_VERSION
        or metadata.get("status") != "complete"
        or metadata.get("pair_fields") != list(PAIR_FIELDS)
        or any(metadata.get(key) != value for key, value in fingerprints.items())
        or metadata.get("pair_csv_sha256") != sha256_file(csv_path)
    ):
        raise ValueError("Existing Fit3D pair metadata fingerprint mismatch")
    _validate_pair_csv(csv_path, metadata)
    return metadata


def _write_staged_completion_marker(
    path: Path,
    artifacts_root: Path,
    canonical_and_staged: list[tuple[Path, Path]],
    fingerprints: Mapping[str, object],
) -> None:
    records = []
    for canonical, staged in canonical_and_staged:
        records.append({
            "path": canonical.relative_to(artifacts_root).as_posix(),
            "bytes": staged.stat().st_size,
            "sha256": sha256_file(staged),
        })
    atomic_write_json(
        path,
        {
            "status": "complete",
            "metadata": dict(fingerprints),
            "outputs": records,
        },
    )


def build_proxy_pairs(
    artifacts_root: Path,
    config: PairwiseConfig,
    *,
    seed: int = 42,
    layout: ArtifactLayout | None = None,
) -> dict[str, object]:
    """Validate all immutable inputs and publish deterministic pair artifacts.

    ``artifacts_root`` is where pair outputs and their marker live (the fold root
    in a fold layout); windows are read from ``layout.source_root``.
    """

    if seed != 42:
        raise ValueError("Fit3D pilot pair seed must be 42")
    if len(config.actions) < 2 or tuple(config.phase_starts) != (0, 16, 32, 48, 64):
        raise ValueError("Fit3D pair scope requires at least two actions and five phases")

    layout = resolve_layout(artifacts_root, config, layout)
    artifacts_root = layout.output_root
    source_root = layout.source_root
    metadata_root = layout.metadata_root
    manifest_path = layout.manifest_path
    preprocess_marker_path = layout.source_preprocess_marker
    calibration_path = metadata_root / "fit3d_proxy_calibration.json"
    medoid_path = metadata_root / "fit3d_action_medoids.json"
    csv_path = metadata_root / "fit3d_proxy_pairs.csv"
    metadata_path = metadata_root / "fit3d_proxy_pairs.json"
    marker_path = metadata_root / "pairs.complete.json"
    fingerprints = _input_fingerprints(
        config,
        seed,
        manifest_path,
        calibration_path,
        medoid_path,
        preprocess_marker_path,
    )
    canonical_paths = (csv_path, metadata_path, marker_path)
    existing_generation: dict[str, object] | None = None
    if marker_path.exists():
        existing_generation = _validate_existing_generation(
            artifacts_root,
            csv_path,
            metadata_path,
            marker_path,
            fingerprints,
        )
    elif any(path.exists() for path in canonical_paths):
        raise ValueError(
            "Incomplete existing Fit3D pair generation is immutable; "
            "use a new artifact root"
        )

    gated_manifest_path = layout.gate(config)
    if gated_manifest_path.resolve() != manifest_path.resolve():
        raise ValueError("Fit3D preprocess gate returned an unexpected manifest")
    rows = _load_manifest(manifest_path)
    _validate_rows(rows, source_root, config, layout.source_config)
    rows = sorted(
        rows,
        key=lambda row: (
            SPLITS.index(str(row["split"])),
            str(row["subject"]),
            str(row["action"]),
            str(row["camera"]),
            int(row["repetition_index"]),
            int(row["phase_index"]),
            str(row["window_path"]),
        ),
    )
    model_cache: dict[tuple[Path, str], np.ndarray] = {}
    for row in rows:
        if str(row["split"]) != config.logical_split(str(row["subject"])):
            raise ValueError("Candidate split differs from configured subject split")
        _validate_model_phase(source_root, row, model_cache)

    calibration = _validate_calibration(calibration_path, manifest_path, config)
    _validate_calibration_counts(calibration, rows, config)
    reference_rows = _validate_medoids(
        medoid_path,
        calibration_path,
        manifest_path,
        rows,
        config,
    )
    scales = calibration["scales"]

    same_rows: list[dict[str, object]] = []
    candidate_by_pair_id: dict[str, dict[str, object]] = {}
    vicon_cache: dict[tuple[str, str, int], np.ndarray] = {}

    def vicon(row: dict[str, object]) -> np.ndarray:
        key = (
            str(row["artifact_subject_root"]),
            str(row["window_path"]),
            int(row["phase_index"]),
        )
        if key not in vicon_cache:
            vicon_cache[key] = load_vicon_phase(source_root, row)
        return vicon_cache[key]

    for candidate in rows:
        phase = int(candidate["phase_index"])
        reference = reference_rows[(str(candidate["action"]), phase)]
        pair = make_pair_row(
            reference,
            candidate,
            vicon(reference),
            vicon(candidate),
            scales,
            config.vicon,
            "same_action",
        )
        same_rows.append(pair)
        candidate_by_pair_id[str(pair["pair_id"])] = candidate

    cross_rows: list[dict[str, object]] = []
    for selected, reference_action in select_cross_candidates(
        same_rows,
        config.actions,
        seed,
    ):
        candidate = candidate_by_pair_id[str(selected["pair_id"])]
        phase = int(candidate["phase_index"])
        reference = reference_rows[(reference_action, phase)]
        cross_rows.append(
            make_pair_row(
                reference,
                candidate,
                vicon(reference),
                vicon(candidate),
                scales,
                config.vicon,
                "cross_action",
            )
        )

    pair_rows = same_rows + cross_rows
    pair_ids = [str(row["pair_id"]) for row in pair_rows]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("Fit3D canonical pair_id collision")
    if len(same_rows) != len(rows):
        raise ValueError("Fit3D same-action pair count differs from manifest")

    by_split, by_type, by_split_type = _counts(pair_rows)
    output_without_csv_hash: dict[str, object] = {
        "schema_version": PAIR_SCHEMA_VERSION,
        "status": "complete",
        "seed": seed,
        "preprocessing_contract_id": config.preprocessing_contract_id,
        "pair_fields": list(PAIR_FIELDS),
        "pair_count": len(pair_rows),
        "counts_by_split": by_split,
        "counts_by_type": by_type,
        "counts_by_split_type": by_split_type,
        **fingerprints,
    }
    expected_csv_bytes = _pair_csv_bytes(pair_rows)
    expected_output = {
        **output_without_csv_hash,
        "pair_csv_sha256": hashlib.sha256(expected_csv_bytes).hexdigest(),
    }
    if existing_generation is not None:
        if csv_path.read_bytes() != expected_csv_bytes:
            raise ValueError(
                "Existing Fit3D pair CSV differs from deterministic generation; "
                "use a new artifact root"
            )
        if existing_generation != expected_output:
            raise ValueError(
                "Existing Fit3D pair metadata differs from deterministic generation; "
                "use a new artifact root"
            )
        return existing_generation

    staging_root = metadata_root / f".fit3d_proxy_pairs.staging-{uuid.uuid4().hex}"
    staged_csv = staging_root / csv_path.name
    staged_metadata = staging_root / metadata_path.name
    staged_marker = staging_root / marker_path.name
    promoted: list[Path] = []
    try:
        staging_root.mkdir(parents=True, exist_ok=False)
        _write_pair_csv(staged_csv, pair_rows)
        output = expected_output
        if sha256_file(staged_csv) != output["pair_csv_sha256"]:
            raise ValueError("Staged Fit3D pair CSV hash mismatch")
        atomic_write_json(staged_metadata, output)
        _write_staged_completion_marker(
            staged_marker,
            artifacts_root,
            [
                (csv_path, staged_csv),
                (metadata_path, staged_metadata),
            ],
            fingerprints,
        )

        if _input_fingerprints(
            config,
            seed,
            manifest_path,
            calibration_path,
            medoid_path,
            preprocess_marker_path,
        ) != fingerprints:
            raise ValueError(
                "Fit3D pair inputs changed during generation; use a new artifact root"
            )
        if any(path.exists() for path in canonical_paths):
            raise ValueError(
                "Fit3D pair outputs appeared during generation; use a new artifact root"
            )

        os.replace(staged_csv, csv_path)
        promoted.append(csv_path)
        os.replace(staged_metadata, metadata_path)
        promoted.append(metadata_path)
        os.replace(staged_marker, marker_path)
        promoted.append(marker_path)
        return _validate_existing_generation(
            artifacts_root,
            csv_path,
            metadata_path,
            marker_path,
            fingerprints,
        )
    except BaseException:
        for path in reversed(promoted):
            path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    add_source_root_argument(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config, layout = layout_from_cli(args.artifacts_root, args.config, args.source_root)
    output = build_proxy_pairs(
        args.artifacts_root,
        config,
        seed=args.seed,
        layout=layout,
    )
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
