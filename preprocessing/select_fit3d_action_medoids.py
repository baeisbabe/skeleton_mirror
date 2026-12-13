"""Select deterministic train-only full-repetition Fit3D action medoids."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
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
from preprocessing.fit3d_pairwise_io import atomic_write_json, sha256_file
from preprocessing.proxy_calibration import (
    CALIBRATION_SCHEMA_VERSION,
    _load_json_object,
    _load_manifest,
    _require_preprocess_gate,
    _resolved_within,
    _validate_rows,
)
from preprocessing.proxy_geometry import (
    COMPONENTS,
    WEIGHTS,
    component_distances,
    score_components,
)


ALLOWED_SPLITS = {"train", "validation", "test"}
MEDOID_SCHEMA_VERSION = "fit3d_action_medoids_v1"
PHASES = (0, 1, 2, 3, 4)


def _validated_train_repetition(
    item: Mapping[str, object],
    schema: Mapping[str, object],
) -> np.ndarray:
    try:
        joint_count = int(schema["joint_count"])
        values = np.asarray(item["vicon_repetition"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid full Vicon repetition: {exc}") from exc
    expected = (128, joint_count, 3)
    if values.shape != expected:
        raise ValueError(f"Expected full Vicon repetition shape {expected}, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Full Vicon repetition contains non-finite values")
    return values


def select_action_medoids(
    repetitions: list[dict[str, object]],
    calibration: Mapping[str, float],
    schema: Mapping[str, object],
    *,
    reference_camera: str | None = None,
) -> dict[str, dict[str, object]]:
    """Select one real train repetition per action using calibrated geometry."""

    by_action: dict[str, list[dict[str, object]]] = {}
    for item in repetitions:
        try:
            split = str(item["split"])
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Repetition is missing split: {exc}") from exc
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Unknown split in medoid candidates: {split}")
        if split != "train":
            continue
        try:
            action = str(item["action"])
            str(item["subject_id"])
            int(item["repetition_index"])
            camera = str(item["camera"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid train medoid identity: {exc}") from exc
        if not camera.strip():
            raise ValueError("Train medoid candidate camera must be non-empty")
        if reference_camera is not None and camera != reference_camera:
            continue
        candidate = dict(item)
        candidate["camera"] = camera
        candidate["vicon_repetition"] = _validated_train_repetition(item, schema)
        by_action.setdefault(action, []).append(candidate)

    medoids: dict[str, dict[str, object]] = {}
    for action in sorted(by_action):
        candidates = sorted(
            by_action[action],
            key=lambda item: (
                str(item["subject_id"]),
                int(item["repetition_index"]),
                str(item["camera"]),
            ),
        )
        if len(candidates) < 2:
            raise ValueError(
                f"Action requires at least two train repetitions: {action}"
            )

        mean_distances: list[float] = []
        for index, candidate in enumerate(candidates):
            totals: list[float] = []
            for other_index, other in enumerate(candidates):
                if index == other_index:
                    continue
                raw = component_distances(
                    np.asarray(candidate["vicon_repetition"]),
                    np.asarray(other["vicon_repetition"]),
                    schema,
                )
                totals.append(score_components(raw, calibration)["d_total"])
            mean_distances.append(float(np.mean(totals)))

        winner_index = min(
            range(len(candidates)),
            key=lambda index: (
                mean_distances[index],
                str(candidates[index]["subject_id"]),
                int(candidates[index]["repetition_index"]),
                str(candidates[index]["camera"]),
            ),
        )
        winner = candidates[winner_index]
        try:
            window_path = str(winner["window_path"])
            subject_root = str(winner["artifact_subject_root"])
            repetition_key = str(winner["vicon_repetition_key"])
            camera = str(winner["camera"])
        except KeyError as exc:
            raise ValueError(f"Train medoid source is missing {exc.args[0]}") from exc
        medoids[action] = {
            "reference_type": "train_split_vicon_medoid",
            "split": "train",
            "subject_id": str(winner["subject_id"]),
            "camera": camera,
            "action": action,
            "repetition_index": int(winner["repetition_index"]),
            "mean_distance": mean_distances[winner_index],
            "window_path": window_path,
            "artifact_subject_root": subject_root,
            "vicon_repetition_key": repetition_key,
            "phase_windows": {
                str(phase): {
                    "window_path": window_path,
                    "vicon_repetition_key": repetition_key,
                    "phase_index": phase,
                }
                for phase in range(5)
            },
        }
    return medoids


def deduplicate_manifest_repetitions(
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Collapse five phase rows into one unambiguous repetition record."""

    groups: dict[
        tuple[str, str, int, str],
        dict[str, object],
    ] = {}
    seen_phases: dict[tuple[str, str, int, str], set[int]] = {}
    consistent_fields = (
        "split",
        "artifact_subject_root",
        "window_path",
        "vicon_repetition_key",
    )
    for row in rows:
        try:
            subject = str(row["subject"])
            action = str(row["action"])
            repetition = int(row["repetition_index"])
            camera = str(row["camera"])
            phase = int(row["phase_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid manifest repetition identity: {exc}") from exc
        if repetition < 0:
            raise ValueError("Manifest repetition_index must be non-negative")
        if phase not in PHASES:
            raise ValueError(f"Manifest repetition phases must be 0..4, got {phase}")
        identity = (subject, action, repetition, camera)
        if identity not in groups:
            try:
                groups[identity] = {
                    "split": str(row["split"]),
                    "subject_id": subject,
                    "camera": camera,
                    "action": action,
                    "repetition_index": repetition,
                    "artifact_subject_root": str(row["artifact_subject_root"]),
                    "window_path": str(row["window_path"]),
                    "vicon_repetition_key": str(row["vicon_repetition_key"]),
                }
            except KeyError as exc:
                raise ValueError(
                    f"Manifest repetition is missing {exc.args[0]}"
                ) from exc
            seen_phases[identity] = set()
        else:
            representative = groups[identity]
            for field in consistent_fields:
                expected = representative[field]
                actual = str(row.get(field, ""))
                if actual != expected:
                    raise ValueError(
                        f"Manifest repetition has inconsistent {field}: "
                        f"{identity}: {actual!r} != {expected!r}"
                    )
        if phase in seen_phases[identity]:
            raise ValueError(
                f"Manifest repetition has duplicate phase {phase}: {identity}"
            )
        seen_phases[identity].add(phase)

    expected_phases = set(PHASES)
    for identity, phases in seen_phases.items():
        if phases != expected_phases:
            raise ValueError(
                f"Manifest repetition requires phases 0..4 exactly once: "
                f"{identity}: {sorted(phases)}"
            )
    return sorted(
        groups.values(),
        key=lambda item: (
            str(item["action"]),
            str(item["subject_id"]),
            int(item["repetition_index"]),
            str(item["camera"]),
        ),
    )


def _validate_calibration(
    calibration_path: Path,
    manifest_path: Path,
    config: PairwiseConfig,
) -> dict[str, object]:
    calibration = _load_json_object(calibration_path, "proxy calibration")
    if calibration.get("status") != "complete":
        raise ValueError("Proxy calibration is not complete")
    if calibration.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
        raise ValueError("Proxy calibration schema_version mismatch")
    if calibration.get("source_split") != "train":
        raise ValueError("Proxy calibration source_split must be train")
    if calibration.get("excluded_splits") != ["validation", "test"]:
        raise ValueError("Proxy calibration excluded_splits mismatch")
    if calibration.get("pair_contract") != "same_action_same_phase_unordered":
        raise ValueError("Proxy calibration pair_contract mismatch")
    if (
        calibration.get("preprocessing_contract_id")
        != config.preprocessing_contract_id
    ):
        raise ValueError("Proxy calibration preprocessing contract mismatch")
    if calibration.get("train_subjects") != list(config.train_subjects):
        raise ValueError("Proxy calibration train_subjects mismatch")
    if calibration.get("actions") != list(config.actions):
        raise ValueError("Proxy calibration actions mismatch")
    if calibration.get("phases") != list(PHASES):
        raise ValueError("Proxy calibration phases mismatch")
    if calibration.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("Proxy calibration manifest hash mismatch")
    if calibration.get("weights") != dict(WEIGHTS):
        raise ValueError("Proxy calibration weights mismatch")
    scales = calibration.get("scales")
    if not isinstance(scales, dict):
        raise ValueError("Proxy calibration scales are invalid")
    if set(scales) != set(COMPONENTS):
        raise ValueError(
            "Proxy calibration scales keys must be exactly "
            f"{list(COMPONENTS)}"
        )
    try:
        score_components(
            {"pos": 0.0, "bone": 0.0, "angle": 0.0, "vel": 0.0},
            scales,
        )
    except ValueError as exc:
        raise ValueError(f"Proxy calibration scales are invalid: {exc}") from exc
    return calibration


def _load_train_repetitions(
    repetitions: list[dict[str, object]],
    artifacts_root: Path,
    config: PairwiseConfig,
) -> list[dict[str, object]]:
    artifacts_resolved = artifacts_root.resolve()
    loaded: list[dict[str, object]] = []
    for repetition in repetitions:
        split = str(repetition["split"])
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Unknown split in medoid manifest: {split}")
        if split != "train":
            continue
        subject = str(repetition["subject_id"])
        expected_subject_root = (
            artifacts_resolved / "subjects" / subject
        ).resolve()
        subject_root = _resolved_within(
            artifacts_resolved,
            repetition["artifact_subject_root"],
            "artifact subject",
        )
        if subject_root != expected_subject_root:
            raise ValueError(f"Manifest subject root mismatch for {subject}")
        try:
            window_path = (
                subject_root / str(repetition["window_path"])
            ).resolve()
            window_path.relative_to(subject_root)
        except (KeyError, OSError, ValueError) as exc:
            raise ValueError(
                "Manifest window_path outside subject root: "
                f"{repetition.get('window_path')}"
            ) from exc
        try:
            key = str(repetition["vicon_repetition_key"])
            with np.load(window_path, allow_pickle=False) as payload:
                values = np.asarray(payload[key])
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid full Vicon repetition payload: {window_path}: {exc}"
            ) from exc
        item = dict(repetition)
        item["vicon_repetition"] = _validated_train_repetition(
            {"vicon_repetition": values},
            config.vicon,
        )
        loaded.append(item)
    return loaded


def build_action_medoids(
    artifacts_root: Path,
    config: PairwiseConfig,
    calibration_path: Path | None = None,
    *,
    layout: ArtifactLayout | None = None,
) -> dict[str, object]:
    """Validate all upstream gates and atomically publish fixed action medoids."""

    if tuple(config.phase_starts) != (0, 16, 32, 48, 64):
        raise ValueError("Fit3D medoid phase protocol differs from phases 0..4")

    layout = resolve_layout(artifacts_root, config, layout)
    source_root = layout.source_root
    manifest_path = layout.gate(config)
    rows = _load_manifest(manifest_path)
    _validate_rows(rows, source_root, config, layout.source_config)
    repetitions = deduplicate_manifest_repetitions(rows)
    if config.pilot_expectations and len(repetitions) != config.pilot_expectations[
        "repetitions"
    ]:
        raise ValueError("Medoid manifest repetition count mismatch")

    calibration_path = (
        Path(calibration_path).resolve()
        if calibration_path is not None
        else layout.metadata_root / "fit3d_proxy_calibration.json"
    )
    calibration = _validate_calibration(calibration_path, manifest_path, config)
    train_repetitions = _load_train_repetitions(
        repetitions,
        source_root,
        config,
    )
    train_repetitions = [
        item
        for item in train_repetitions
        if str(item["camera"]) == config.reference_camera
    ]
    train_actions = {str(item["action"]) for item in train_repetitions}
    if train_actions != set(config.actions):
        raise ValueError("Train medoid candidates do not cover configured actions")
    counts = {
        action: sum(
            str(item["action"]) == action for item in train_repetitions
        )
        for action in config.actions
    }
    if any(count < 2 for count in counts.values()):
        raise ValueError(
            "Each configured action requires at least two train repetitions"
        )

    medoids = select_action_medoids(
        train_repetitions,
        calibration["scales"],
        config.vicon,
        reference_camera=config.reference_camera,
    )
    if set(medoids) != set(config.actions):
        raise ValueError("Medoid output does not contain exactly the configured actions")
    if any(item.get("split") != "train" for item in medoids.values()):
        raise ValueError("A non-train medoid candidate was selected")

    output: dict[str, object] = {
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
        "actions": medoids,
    }
    atomic_write_json(
        layout.metadata_root / "fit3d_action_medoids.json",
        output,
    )
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--calibration",
        type=Path,
        help=(
            "Saved train calibration JSON; defaults to "
            "ARTIFACTS_ROOT/metadata/fit3d_proxy_calibration.json"
        ),
    )
    add_source_root_argument(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config, layout = layout_from_cli(args.artifacts_root, args.config, args.source_root)
    output = build_action_medoids(
        args.artifacts_root,
        config,
        args.calibration,
        layout=layout,
    )
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
