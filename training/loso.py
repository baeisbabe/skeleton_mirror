"""Fit3D leave-one-subject-out CV for the deployed pairwise setup.

Each fold rebuilds calibration, medoids and pairs from its own six train subjects
(read-only shared source windows), then trains and evaluates every requested
input normalization with the adopted (best-pre-m1) setup: Temporal 4-bin +
Directional + Frozen, single-stage SmoothL1 (beta 0.02), sqrt target, validation
front MAE selection, seed 42. ``--encoder-arch`` picks the frozen SkeletonGCL
encoder (ctrgcn or agcn); each encoder needs its own output root.
Fold k: test = subject k, validation = subject k+1 (wrapping), train = the rest.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.pairwise import evaluate_condition
from preprocessing.build_fit3d_proxy_pairs import build_proxy_pairs
from preprocessing.fit3d_artifact_layout import ArtifactLayout
from preprocessing.fit3d_pairwise_config import load_config
from preprocessing.fit3d_pairwise_io import atomic_write_json, sha256_file
from preprocessing.loso_folds import (
    FoldAssignment,
    loso_fold_assignments,
    require_outside_source,
    write_fold_workspace,
)
from preprocessing.proxy_calibration import build_train_calibration
from preprocessing.select_fit3d_action_medoids import build_action_medoids
from model.backbone import ENCODER_ARCHS, normalize_encoder_arch
from preprocessing.skeleton_normalization import normalize_input_normalization
from training.pairwise import (
    LEGACY_TRAINING_DEFAULTS,
    TrainingConfig,
    train_condition,
)
from model.losses.pairwise import APPROVED_SMOOTH_L1_BETAS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "data/processed/fit3d_pairwise_full_all4_v1"
DEFAULT_CONFIG = PROJECT_ROOT / "configs/fit3d_pairwise_full_all4.json"
DEFAULT_BACKBONES = {
    "ctrgcn": PROJECT_ROOT / "checkpoints/ctrgcn_ntu_skeletongcl_best.pt",
    "agcn": PROJECT_ROOT / "checkpoints/agcn_ntu_skeletongcl_best.pt",
}
DEFAULT_BACKBONE = DEFAULT_BACKBONES["ctrgcn"]
LOSO_CONDITIONS = ("root_only_ntu_axes", "body_scale_v2")
# root_only = input contract of the original deployed checkpoint (pre-2026-11 baseline);
# selectable with --conditions root_only for the version comparison, never a default.
ALLOWED_LOSO_CONDITIONS = (*LOSO_CONDITIONS, "root_only")
PLAN_SCHEMA_VERSION = "fit3d_loso_plan_v1"
FOLD_COMPLETE_SCHEMA_VERSION = "fit3d_loso_fold_condition_v1"
CONDITION = "pairwise_smoothl1"
PAIRS_NAME = "fit3d_proxy_pairs.csv"
# Medoid-distance Vicon proxy labels. The retired deviation_v1 / deviation_self_v1
# (M1) learned-error labels live only in git history (tag best-pre-m1 and later commits).
DEPLOYED_READOUT = "temporal_4bin_v1"
DEPLOYED_HEAD = "directional_v1"
# Adopted recipe (best-pre-m1, "V2"): single stage, SmoothL1 beta 0.02.
DEPLOYED_RECIPE: dict[str, object] = {
    "stage1_epochs": 0,
    "stage2_max_epochs": 30,
    "smooth_l1_beta": 0.02,
}


def training_config_for(
    input_normalization: str,
    *,
    smoke: bool,
    encoder_arch: str = "ctrgcn",
    recipe: dict[str, object] | None = None,
) -> TrainingConfig:
    recipe = {**DEPLOYED_RECIPE, **(recipe or {})}
    return TrainingConfig(
        seed=42,
        batch_size=32,
        stage1_epochs=min(1, int(recipe["stage1_epochs"])) if smoke else int(recipe["stage1_epochs"]),
        stage2_max_epochs=1 if smoke else int(recipe["stage2_max_epochs"]),
        encoder_lr=1e-5,
        readout_lr=1e-4,
        head_lr=1e-4,
        weight_decay=1e-4,
        gradient_clip=1.0,
        patience=5,
        maximum_batches_per_epoch=1 if smoke else None,
        lambda_rank=0.0,
        selection_metric="validation_front_mae",
        readout=DEPLOYED_READOUT,
        pairwise_head=DEPLOYED_HEAD,
        fine_tune_mode="frozen",
        target_transform="sqrt",
        input_normalization=input_normalization,
        encoder_arch=encoder_arch,
        smooth_l1_beta=float(recipe["smooth_l1_beta"]),
    )


def _plan_training_fields(config: TrainingConfig) -> dict[str, object]:
    """Training block of loso_plan.json; fields added later are omitted at their
    legacy value so plans frozen before they existed still match."""

    return {
        key: value
        for key, value in asdict(config).items()
        if key != "input_normalization"
        and not (key in LEGACY_TRAINING_DEFAULTS and value == LEGACY_TRAINING_DEFAULTS[key])
    }


def _build_plan(
    *,
    source_root: Path,
    config_path: Path,
    backbone_checkpoint: Path,
    folds: Sequence[FoldAssignment],
    smoke: bool,
    encoder_arch: str,
    recipe: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "source_root": str(source_root),
        "source_config": str(config_path),
        "source_config_sha256": sha256_file(config_path),
        "source_manifest_sha256": sha256_file(
            source_root / "metadata/fit3d_windows_manifest.jsonl"
        ),
        "encoder_arch": encoder_arch,
        "backbone_checkpoint": str(backbone_checkpoint),
        "backbone_checkpoint_sha256": sha256_file(backbone_checkpoint),
        "smoke": smoke,
        "rule": "test=S[k], validation=S[(k+1) mod n], train=rest",
        "folds": [fold.to_dict() for fold in folds],
        "conditions": list(LOSO_CONDITIONS),
        "training": _plan_training_fields(
            training_config_for(
                LOSO_CONDITIONS[0],
                smoke=smoke,
                encoder_arch=encoder_arch,
                recipe=recipe,
            )
        ),
    }


def _freeze_plan(output_root: Path, plan: dict[str, object]) -> None:
    path = output_root / "loso_plan.json"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != plan:
            raise ValueError(
                f"LOSO plan differs from the frozen plan at {path}; use a new --output-root"
            )
        return
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, plan)


def _prepare_fold(
    source_root: Path,
    config_path: Path,
    source_config,
    fold: FoldAssignment,
    fold_root: Path,
) -> Path:
    """Publish the fold workspace and its train-only calibration/medoids/pairs."""

    write_fold_workspace(source_root, config_path, fold, fold_root)
    fold_config = load_config(fold_root / "fold_config.json")
    layout = ArtifactLayout.for_fold(source_root, source_config, fold_root)
    if not (layout.metadata_root / "pairs.complete.json").is_file():
        build_train_calibration(fold_root, fold_config, layout=layout)
        build_action_medoids(fold_root, fold_config, layout=layout)
    build_proxy_pairs(fold_root, fold_config, seed=42, layout=layout)
    return layout.metadata_root / PAIRS_NAME


def run_loso(
    *,
    source_root: Path,
    config_path: Path,
    backbone_checkpoint: Path,
    output_root: Path,
    device: torch.device,
    folds: Sequence[int] | None = None,
    conditions: Sequence[str] = LOSO_CONDITIONS,
    encoder_arch: str = "ctrgcn",
    recipe: dict[str, object] | None = None,
    resume: bool = False,
    smoke: bool = False,
    dry_run: bool = False,
    feature_cache: bool = False,
) -> dict[str, object]:
    source_root = Path(source_root).resolve()
    config_path = Path(config_path).resolve()
    backbone_checkpoint = Path(backbone_checkpoint).resolve()
    output_root = Path(output_root).resolve()
    require_outside_source(source_root, output_root, "LOSO --output-root")
    source_config = load_config(config_path)
    assignments = loso_fold_assignments(source_config.all_subjects)
    selected = list(range(len(assignments))) if folds is None else list(folds)
    for index in selected:
        if not 0 <= index < len(assignments):
            raise ValueError(f"Unknown fold index {index}; expected 0..{len(assignments) - 1}")
    selected_conditions = [str(name) for name in conditions]
    for name in selected_conditions:
        if name not in ALLOWED_LOSO_CONDITIONS:
            raise ValueError(f"Unknown LOSO condition: {name}; expected {ALLOWED_LOSO_CONDITIONS}")
        normalize_input_normalization(name)

    encoder_arch = normalize_encoder_arch(encoder_arch)
    unknown = set(recipe or {}) - set(DEPLOYED_RECIPE)
    if unknown:
        raise ValueError(f"Unknown recipe keys: {sorted(unknown)}")
    # Validate the recipe before any fold work starts.
    training_config_for(LOSO_CONDITIONS[-1], smoke=smoke, recipe=recipe)

    fits = [
        {
            "fold": index,
            "condition": name,
            "test": list(assignments[index].test),
            "validation": list(assignments[index].validation),
            "output": str(output_root / f"fold_{index}" / name),
        }
        for index in selected
        for name in selected_conditions
    ]
    if dry_run:
        return {
            "dry_run": True,
            "encoder_arch": encoder_arch,
            "recipe": {**DEPLOYED_RECIPE, **(recipe or {})},
            "output_root": str(output_root),
            "folds": [fold.to_dict() for fold in assignments],
            "fits": fits,
        }

    plan = _build_plan(
        source_root=source_root,
        config_path=config_path,
        backbone_checkpoint=backbone_checkpoint,
        folds=assignments,
        smoke=smoke,
        encoder_arch=encoder_arch,
        recipe=recipe,
    )
    _freeze_plan(output_root, plan)
    results: list[dict[str, object]] = []
    for index in selected:
        fold = assignments[index]
        fold_root = output_root / f"fold_{index}"
        print(f"[fold {index}] test={fold.test[0]} validation={fold.validation[0]}: pairs", flush=True)
        pair_csv = _prepare_fold(source_root, config_path, source_config, fold, fold_root)
        fold_config_path = fold_root / "fold_config.json"
        pair_sha = sha256_file(pair_csv)
        for name in selected_conditions:
            condition_root = fold_root / name
            marker = condition_root / "fold.complete.json"
            if marker.is_file():
                stored = json.loads(marker.read_text(encoding="utf-8"))
                if stored.get("pair_csv_sha256") != pair_sha:
                    raise RuntimeError(f"Completed fold marker pair hash differs: {marker}")
                if not resume:
                    raise RuntimeError(
                        f"Fold {index} {name} is already complete; pass --resume to skip it"
                    )
                print(f"[fold {index}] {name}: already complete, skipped", flush=True)
                results.append(stored)
                continue
            print(f"[fold {index}] {name}: training", flush=True)
            training = train_condition(
                condition=CONDITION,
                artifacts_root=source_root,
                config_path=fold_config_path,
                pair_csv=pair_csv,
                backbone_checkpoint=backbone_checkpoint,
                output_root=condition_root,
                device=device,
                training_config=training_config_for(
                    name,
                    smoke=smoke,
                    encoder_arch=encoder_arch,
                    recipe=recipe,
                ),
                resume=resume,
                metadata_root=fold_root / "metadata",
                feature_cache_dir=output_root / "feature_cache" if feature_cache else None,
            )
            if smoke:
                results.append({"fold": index, "condition": name, "smoke": True})
                continue
            best = Path(str(training["best_checkpoint"]))
            evaluations = {}
            for split in ("validation", "test"):
                print(f"[fold {index}] {name}: {split} evaluation", flush=True)
                evaluate_condition(
                    condition=CONDITION,
                    split=split,
                    artifacts_root=source_root,
                    config_path=fold_config_path,
                    pair_csv=pair_csv,
                    backbone_checkpoint=backbone_checkpoint,
                    trained_checkpoint=best,
                    output_root=condition_root,
                    device=device,
                    batch_size=32,
                    authorize_test=split == "test",
                    resume=resume,
                )
                evaluations[split] = str(
                    condition_root / "evaluation" / CONDITION / split / "metrics.json"
                )
            payload = {
                "schema_version": FOLD_COMPLETE_SCHEMA_VERSION,
                "status": "complete",
                "fold": fold.to_dict(),
                "condition": name,
                "input_normalization": name,
                "encoder_arch": encoder_arch,
                "readout": DEPLOYED_READOUT,
                "pairwise_head": DEPLOYED_HEAD,
                "pair_csv": str(pair_csv),
                "pair_csv_sha256": pair_sha,
                "best_checkpoint": str(best),
                "best_checkpoint_sha256": sha256_file(best),
                "evaluation": evaluations,
            }
            atomic_write_json(marker, payload)
            results.append(payload)
    return {"output_root": str(output_root), "smoke": smoke, "results": results}


def _parse_folds(value: str) -> list[int] | None:
    if value == "all":
        return None
    try:
        return [int(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--folds must be 'all' or e.g. 0,3") from exc


def _parse_conditions(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--encoder-arch", choices=ENCODER_ARCHS, default="ctrgcn")
    parser.add_argument(
        "--backbone-checkpoint",
        type=Path,
        default=None,
        help="defaults to the SkeletonGCL NTU checkpoint of --encoder-arch",
    )
    recipe = parser.add_argument_group("training recipe (defaults = adopted best-pre-m1 recipe)")
    recipe.add_argument("--stage1-epochs", type=int, default=DEPLOYED_RECIPE["stage1_epochs"],
                        help="0 = single stage (frozen encoder: every epoch selectable)")
    recipe.add_argument("--stage2-max-epochs", type=int, default=DEPLOYED_RECIPE["stage2_max_epochs"])
    recipe.add_argument("--smooth-l1-beta", type=float, choices=APPROVED_SMOOTH_L1_BETAS,
                        default=DEPLOYED_RECIPE["smooth_l1_beta"])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--folds", type=_parse_folds, default=None, help="'all' or e.g. 0,3")
    parser.add_argument(
        "--conditions",
        type=_parse_conditions,
        default=list(LOSO_CONDITIONS),
        help="comma list of root_only_ntu_axes,body_scale_v2",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--feature-cache",
        action="store_true",
        help="Encode each window once with the frozen encoder and reuse it across epochs/folds",
    )
    return parser.parse_args(argv)


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_loso(
        source_root=args.source_root,
        config_path=args.config,
        backbone_checkpoint=args.backbone_checkpoint or DEFAULT_BACKBONES[args.encoder_arch],
        output_root=args.output_root,
        device=_resolve_device(args.device) if not args.dry_run else torch.device("cpu"),
        folds=args.folds,
        conditions=args.conditions,
        encoder_arch=args.encoder_arch,
        recipe={
            "stage1_epochs": args.stage1_epochs,
            "stage2_max_epochs": args.stage2_max_epochs,
            "smooth_l1_beta": args.smooth_l1_beta,
        },
        resume=args.resume,
        smoke=args.smoke,
        dry_run=args.dry_run,
        feature_cache=args.feature_cache,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
