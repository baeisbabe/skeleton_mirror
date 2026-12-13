from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.fit3d_pairwise_io import atomic_write_json, sha256_file
from preprocessing.skeleton_normalization import normalize_input_normalization
from training.pairwise_data import (
    Fit3DPairDataset,
    candidate_camera,
    candidate_identity,
    load_pair_rows,
    reference_group,
)
from model.pairwise import (
    PairwiseCTRGCN,
    PairwiseModelSpec,
    build_pairwise_model,
    load_compatible_backbone,
)
from preprocessing.proxy_targets import (
    normalize_target_transform,
    restore_proxy_scores,
    transform_proxy_scores,
)
from evaluation.metrics import coefficient_of_determination
from training.conditions import CONDITIONS
from evaluation.metrics import grouped_spearman


BASELINES = {
    "e0": "ntu",
    "e1": "skeletongcl",
}
ALL_CONDITIONS = tuple(BASELINES) + tuple(CONDITIONS)


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def correlation_metrics(
    target: np.ndarray,
    diagnostic: np.ndarray,
    regression: np.ndarray,
) -> dict[str, float | None]:
    if not (target.shape == diagnostic.shape == regression.shape):
        raise ValueError("Metric arrays must have matching shapes")
    if target.ndim != 1 or target.size == 0:
        raise ValueError("Metric arrays must be non-empty and one-dimensional")
    ranking_defined = (
        target.size >= 2
        and np.unique(target).size >= 2
        and np.unique(diagnostic).size >= 2
    )
    spearman = spearmanr(target, diagnostic).statistic if ranking_defined else math.nan
    kendall = kendalltau(target, diagnostic).statistic if ranking_defined else math.nan
    difference = regression - target
    absolute = np.abs(difference)
    beta = 0.1
    smooth_l1 = np.where(
        absolute < beta,
        0.5 * np.square(difference) / beta,
        absolute - 0.5 * beta,
    )
    return {
        "spearman": _finite_or_none(float(spearman)),
        "kendall": _finite_or_none(float(kendall)),
        "r_squared": coefficient_of_determination(target, regression),
        "mae": float(np.mean(np.abs(difference))),
        "median_absolute_error": float(np.median(absolute)),
        "p90_absolute_error": float(np.quantile(absolute, 0.9)),
        "max_absolute_error": float(np.max(absolute)),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "smooth_l1": float(np.mean(smooth_l1)),
        "bias": float(np.mean(difference)),
        "score_mean": float(np.mean(diagnostic)),
        "score_std": float(np.std(diagnostic)),
        "count": int(target.size),
    }


def scale_regression_metrics(
    *,
    raw_target: np.ndarray,
    diagnostic: np.ndarray,
    regression: np.ndarray,
    target_transform: str,
    diagnostic_on_target_scale: bool,
) -> dict[str, dict[str, float | int | None]]:
    transform = normalize_target_transform(target_transform)
    target = transform_proxy_scores(raw_target, transform)
    restored_regression = restore_proxy_scores(regression, transform)
    restored_diagnostic = (
        restore_proxy_scores(diagnostic, transform)
        if diagnostic_on_target_scale
        else diagnostic
    )
    return {
        "target_scale": correlation_metrics(target, diagnostic, regression),
        "restored_raw_scale": correlation_metrics(
            raw_target,
            restored_diagnostic,
            restored_regression,
        ),
    }


def checkpoint_target_transform(payload: dict[str, object]) -> str:
    training_config = payload.get("training_config")
    if not isinstance(training_config, dict):
        return "raw"
    return normalize_target_transform(
        str(training_config.get("target_transform", "raw"))
    )


def checkpoint_input_normalization(payload: dict[str, object]) -> str:
    """Checkpoints without the field predate it and used root-only windows."""

    return normalize_input_normalization(payload.get("input_normalization"))


def ranking_accuracy(
    rows: list[dict[str, str]],
    scores: np.ndarray,
    minimum_proxy_gap: float = 0.1,
    targets: np.ndarray | None = None,
) -> dict[str, int | float | None]:
    if len(rows) != scores.size:
        raise ValueError("Rows and scores must have matching lengths")
    grouped: dict[tuple[str, str, str, str], list[int]] = {}
    for index, row in enumerate(rows):
        if row["pair_type"] != "same_action":
            continue
        key = (
            row["reference_action"],
            row["reference_subject"],
            row["reference_repetition"],
            row["reference_phase"],
        )
        grouped.setdefault(key, []).append(index)
    eligible = 0
    correct = 0
    ties = 0
    excluded_duplicate = 0
    excluded_close = 0
    for indices in grouped.values():
        for first_position, first in enumerate(indices):
            for second in indices[first_position + 1 :]:
                if candidate_identity(rows[first]) == candidate_identity(rows[second]):
                    excluded_duplicate += 1
                    continue
                target_difference = (
                    float(targets[first] - targets[second])
                    if targets is not None
                    else float(rows[first]["proxy_score"])
                    - float(rows[second]["proxy_score"])
                )
                if abs(target_difference) < minimum_proxy_gap:
                    excluded_close += 1
                    continue
                eligible += 1
                score_difference = float(scores[first] - scores[second])
                if score_difference == 0.0:
                    ties += 1
                elif target_difference * score_difference > 0.0:
                    correct += 1
    return {
        "eligible_pairs": eligible,
        "correct": correct,
        "ties": ties,
        "excluded_duplicate": excluded_duplicate,
        "excluded_close": excluded_close,
        "accuracy": correct / eligible if eligible else None,
    }


def macro_spearman_metrics(
    rows: list[dict[str, str]],
    scores: np.ndarray,
    targets: np.ndarray | None = None,
) -> dict[str, float | int]:
    if len(rows) != scores.size:
        raise ValueError("Rows and scores must have matching lengths")
    same_indices = [
        index for index, row in enumerate(rows) if row["pair_type"] == "same_action"
    ]
    result = grouped_spearman(
        (
            float(targets[index])
            if targets is not None
            else float(rows[index]["proxy_score"])
            for index in same_indices
        ),
        (float(scores[index]) for index in same_indices),
        (reference_group(rows[index]) for index in same_indices),
    )
    return {
        "spearman": float(result["macro"]),
        "valid_groups": int(result["valid_groups"]),
        "skipped_groups": int(result["skipped_groups"]),
        "total_groups": int(result["total_groups"]),
    }


def roc_auc_from_ranks(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata(scores)
    positive_rank_sum = float(ranks[labels == 1].sum())
    return (
        positive_rank_sum - positives * (positives + 1) / 2
    ) / (positives * negatives)


def separation_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float | int | None]:
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("Separation inputs must be matching one-dimensional arrays")
    same = scores[labels == 1]
    cross = scores[labels == 0]
    same_mean = float(np.mean(same)) if same.size else None
    cross_mean = float(np.mean(cross)) if cross.size else None
    return {
        "same_count": int(same.size),
        "cross_count": int(cross.size),
        "same_mean": same_mean,
        "same_median": float(np.median(same)) if same.size else None,
        "cross_mean": cross_mean,
        "cross_median": float(np.median(cross)) if cross.size else None,
        "separation_gap": (
            same_mean - cross_mean
            if same_mean is not None and cross_mean is not None
            else None
        ),
        "roc_auc": roc_auc_from_ranks(labels, scores),
    }


def claim_test_evaluation(
    marker_path: Path,
    metadata: dict[str, object],
    resume: bool = False,
) -> dict[str, object]:
    if marker_path.exists():
        stored = json.loads(marker_path.read_text(encoding="utf-8"))
        stored_metadata = stored.get("metadata")
        if resume and stored_metadata == metadata:
            return stored
        raise RuntimeError(
            "Test evaluation already claimed with different inputs or without --resume"
        )
    payload = {
        "schema_version": "fit3d_pairwise_test_claim_v1",
        "status": "claimed",
        "metadata": metadata,
    }
    atomic_write_json(marker_path, payload)
    return payload


def _atomic_write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty prediction CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_training_checkpoint(path: Path, device: torch.device) -> dict[str, object]:
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict):
        raise TypeError(f"Invalid trained checkpoint: {path}")
    return payload


def _evaluate_predictions(
    *,
    rows: list[dict[str, str]],
    artifacts_root: Path,
    model: PairwiseCTRGCN | None,
    encoder: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    input_normalization: str = "root_only",
) -> tuple[np.ndarray, np.ndarray | None]:
    loader = DataLoader(
        Fit3DPairDataset(
            artifacts_root, rows, input_normalization=input_normalization
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    scores: list[float] = []
    raw_cosines: list[float] = []
    encoder.eval()
    if model is not None:
        model.eval()
    with torch.no_grad():
        for batch in loader:
            reference = batch["reference_window"].to(device, non_blocking=True)
            candidate = batch["candidate_window"].to(device, non_blocking=True)
            if model is None:
                reference_features = F.normalize(encoder.extract_feature(reference), dim=1)
                candidate_features = F.normalize(encoder.extract_feature(candidate), dim=1)
                cosine = torch.sum(reference_features * candidate_features, dim=1)
                raw_cosines.extend(cosine.cpu().tolist())
                scores.extend(((cosine + 1.0) / 2.0).cpu().tolist())
            else:
                scores.extend(model(reference, candidate, batch["action"]).cpu().tolist())
    return np.asarray(scores), (
        np.asarray(raw_cosines) if model is None else None
    )

def _group_metrics(
    rows: list[dict[str, str]],
    targets: np.ndarray,
    diagnostic: np.ndarray,
    regression: np.ndarray,
    field: str,
) -> dict[str, object]:
    output: dict[str, object] = {}
    values = sorted({row[field] for row in rows})
    for value in values:
        indices = [
            index
            for index, row in enumerate(rows)
            if row[field] == value and row["pair_type"] == "same_action"
        ]
        if not indices:
            continue
        output[value] = correlation_metrics(
            targets[indices],
            diagnostic[indices],
            regression[indices],
        )
    return output


def evaluate_condition(
    *,
    condition: str,
    split: str,
    artifacts_root: Path,
    config_path: Path,
    pair_csv: Path,
    backbone_checkpoint: Path,
    trained_checkpoint: Path | None,
    output_root: Path,
    device: torch.device,
    batch_size: int = 32,
    authorize_test: bool = False,
    resume: bool = False,
) -> dict[str, object]:
    if condition not in ALL_CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    if split == "test" and not authorize_test:
        raise RuntimeError("Test evaluation requires explicit --authorize-test")
    rows = load_pair_rows(pair_csv, split=split)
    if not rows:
        raise ValueError(f"No rows found for split {split}")
    metadata: dict[str, object] = {
        "condition": condition,
        "split": split,
        "config_sha256": sha256_file(config_path),
        "pair_csv_sha256": sha256_file(pair_csv),
        "backbone_checkpoint_sha256": sha256_file(backbone_checkpoint),
    }
    trained_payload: dict[str, object] | None = None
    target_transform = "raw"
    input_normalization = "root_only"
    if condition in CONDITIONS:
        if trained_checkpoint is None or not trained_checkpoint.is_file():
            raise FileNotFoundError(f"Trained checkpoint required for {condition}")
        trained_payload = _load_training_checkpoint(trained_checkpoint, device)
        if trained_payload.get("condition") != condition:
            raise RuntimeError("Trained checkpoint condition mismatch")
        target_transform = checkpoint_target_transform(trained_payload)
        input_normalization = checkpoint_input_normalization(trained_payload)
        metadata["trained_checkpoint_sha256"] = sha256_file(trained_checkpoint)
    metadata["target_transform"] = target_transform
    metadata["input_normalization"] = input_normalization
    encoder_arch = "ctrgcn"
    if trained_payload is not None:
        encoder_arch = PairwiseModelSpec.from_dict(
            trained_payload.get("model_spec")
        ).encoder_arch
    metadata["encoder_arch"] = encoder_arch
    condition_dir = output_root / "evaluation" / condition / split
    condition_dir.mkdir(parents=True, exist_ok=True)
    marker_path = condition_dir / "test.complete.json"
    if split == "test":
        claim_test_evaluation(marker_path, metadata, resume=resume)

    encoder, load_report = load_compatible_backbone(
        backbone_checkpoint, device, encoder_arch=encoder_arch
    )
    model: PairwiseCTRGCN | None = None
    if condition in CONDITIONS:
        assert trained_payload is not None
        for key, expected in (
            ("config_sha256", metadata["config_sha256"]),
            ("pair_csv_sha256", metadata["pair_csv_sha256"]),
            (
                "backbone_checkpoint_sha256",
                metadata["backbone_checkpoint_sha256"],
            ),
        ):
            if trained_payload.get(key) != expected:
                raise RuntimeError(f"Trained checkpoint {key} mismatch")
        model = build_pairwise_model(
            encoder,
            trained_payload.get("model_spec"),
        ).to(device)
        model.load_state_dict(trained_payload["model_state_dict"], strict=True)

    regression_scores, raw_cosines = _evaluate_predictions(
        rows=rows,
        artifacts_root=artifacts_root,
        model=model,
        encoder=encoder,
        device=device,
        batch_size=batch_size,
        input_normalization=input_normalization,
    )
    diagnostic_scores = raw_cosines if raw_cosines is not None else regression_scores
    raw_targets = np.asarray([float(row["proxy_score"]) for row in rows])
    target_scores = transform_proxy_scores(raw_targets, target_transform)
    restored_regression_scores = restore_proxy_scores(
        regression_scores,
        target_transform,
    )
    diagnostic_on_target_scale = raw_cosines is None
    restored_diagnostic_scores = (
        restore_proxy_scores(diagnostic_scores, target_transform)
        if diagnostic_on_target_scale
        else diagnostic_scores
    )
    same_indices = np.asarray(
        [index for index, row in enumerate(rows) if row["pair_type"] == "same_action"],
        dtype=int,
    )
    front_indices = np.asarray(
        [
            index
            for index, row in enumerate(rows)
            if row["pair_type"] == "same_action"
            and candidate_camera(row) == "65906101"
        ],
        dtype=int,
    )
    if front_indices.size == 0:
        raise ValueError("No front-camera same-action rows available for evaluation")
    labels = np.asarray(
        [1 if row["pair_type"] == "same_action" else 0 for row in rows],
        dtype=int,
    )
    target_primary = correlation_metrics(
        target_scores[front_indices],
        diagnostic_scores[front_indices],
        regression_scores[front_indices],
    )
    target_all = correlation_metrics(
        target_scores[same_indices],
        diagnostic_scores[same_indices],
        regression_scores[same_indices],
    )
    restored_primary = correlation_metrics(
        raw_targets[front_indices],
        restored_diagnostic_scores[front_indices],
        restored_regression_scores[front_indices],
    )
    restored_all = correlation_metrics(
        raw_targets[same_indices],
        restored_diagnostic_scores[same_indices],
        restored_regression_scores[same_indices],
    )
    target_scale: dict[str, object] = {
        "primary_regression": target_primary,
        "all_camera_regression": target_all,
        "same_action": target_all,
        "same_action_macro_spearman": macro_spearman_metrics(
            rows,
            diagnostic_scores,
            target_scores,
        ),
        "ranking": ranking_accuracy(
            rows,
            diagnostic_scores,
            targets=target_scores,
        ),
        "by_candidate_action": _group_metrics(
            rows,
            target_scores,
            diagnostic_scores,
            regression_scores,
            "candidate_action",
        ),
        "by_candidate_phase": _group_metrics(
            rows,
            target_scores,
            diagnostic_scores,
            regression_scores,
            "candidate_phase",
        ),
        "by_candidate_subject": _group_metrics(
            rows,
            target_scores,
            diagnostic_scores,
            regression_scores,
            "candidate_subject",
        ),
    }
    restored_raw_scale: dict[str, object] = {
        "primary_regression": restored_primary,
        "all_camera_regression": restored_all,
        "same_action": restored_all,
        "same_action_macro_spearman": macro_spearman_metrics(
            rows,
            restored_diagnostic_scores,
            raw_targets,
        ),
        "ranking": ranking_accuracy(
            rows,
            restored_diagnostic_scores,
            targets=raw_targets,
        ),
        "by_candidate_action": _group_metrics(
            rows,
            raw_targets,
            restored_diagnostic_scores,
            restored_regression_scores,
            "candidate_action",
        ),
        "by_candidate_phase": _group_metrics(
            rows,
            raw_targets,
            restored_diagnostic_scores,
            restored_regression_scores,
            "candidate_phase",
        ),
        "by_candidate_subject": _group_metrics(
            rows,
            raw_targets,
            restored_diagnostic_scores,
            restored_regression_scores,
            "candidate_subject",
        ),
    }
    metrics: dict[str, object] = {
        "schema_version": "fit3d_pairwise_evaluation_v2",
        **metadata,
        "row_count": len(rows),
        "primary_metric": "front_camera_same_action_mae",
        "target_scale": target_scale,
        "restored_raw_scale": restored_raw_scale,
        "primary_regression": target_primary,
        "all_camera_regression": target_all,
        "same_action": target_all,
        "same_action_macro_spearman": target_scale[
            "same_action_macro_spearman"
        ],
        "ranking": target_scale["ranking"],
        "separation": separation_metrics(labels, diagnostic_scores),
        "collapse": {
            "score_std_below_0_01": bool(np.std(diagnostic_scores) < 0.01),
            "score_std": float(np.std(diagnostic_scores)),
        },
        "by_candidate_action": _group_metrics(
            rows,
            target_scores,
            diagnostic_scores,
            regression_scores,
            "candidate_action",
        ),
        "by_candidate_phase": _group_metrics(
            rows,
            target_scores,
            diagnostic_scores,
            regression_scores,
            "candidate_phase",
        ),
        "by_candidate_subject": _group_metrics(
            rows,
            target_scores,
            diagnostic_scores,
            regression_scores,
            "candidate_subject",
        ),
        "backbone_load_report": load_report.to_dict(),
    }
    if trained_checkpoint is not None:
        metrics["trained_checkpoint"] = str(trained_checkpoint)
        metrics["trained_checkpoint_sha256"] = sha256_file(trained_checkpoint)
        metrics["training_best_epoch"] = trained_payload["epoch"]
        metrics["training_selection_metric"] = trained_payload.get(
            "selection_metric",
            "validation_spearman",
        )
        metrics["training_selection_score"] = trained_payload.get(
            "validation_front_mae",
            trained_payload.get("validation_spearman"),
        )
        metrics["training_validation_metrics"] = trained_payload.get(
            "validation_front_metrics",
            trained_payload.get("validation_metrics"),
        )
    if split == "test":
        metrics["test_subjects"] = sorted({row["candidate_subject"] for row in rows})

    prediction_rows: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        prediction_rows.append(
            {
                "pair_id": row["pair_id"],
                "split": row["split"],
                "pair_type": row["pair_type"],
                "reference_action": row["reference_action"],
                "candidate_action": row["candidate_action"],
                "reference_subject": row["reference_subject"],
                "candidate_subject": row["candidate_subject"],
                "reference_repetition": row["reference_repetition"],
                "candidate_repetition": row["candidate_repetition"],
                "reference_phase": row["reference_phase"],
                "candidate_phase": row["candidate_phase"],
                "proxy_score": row["proxy_score"],
                "raw_proxy_score": float(raw_targets[index]),
                "target_score": float(target_scores[index]),
                "diagnostic_score": float(diagnostic_scores[index]),
                "regression_score": float(regression_scores[index]),
                "restored_raw_prediction": float(
                    restored_regression_scores[index]
                ),
                "raw_cosine": (
                    float(raw_cosines[index]) if raw_cosines is not None else ""
                ),
            }
        )
    predictions_path = condition_dir / "predictions.csv"
    metrics_path = condition_dir / "metrics.json"
    histogram_path = condition_dir / "histogram.png"
    _atomic_write_csv(predictions_path, prediction_rows)
    atomic_write_json(metrics_path, metrics)

    same_scores = diagnostic_scores[labels == 1]
    cross_scores = diagnostic_scores[labels == 0]
    histogram_range = (-1.0, 1.0) if condition in BASELINES else (0.0, 1.0)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(same_scores, bins=20, range=histogram_range, alpha=0.65, label="same")
    axis.hist(cross_scores, bins=20, range=histogram_range, alpha=0.65, label="cross")
    axis.set_title(f"{condition.upper()} {split} score distribution")
    axis.set_xlabel("diagnostic score")
    axis.set_ylabel("count")
    axis.legend()
    figure.tight_layout()
    figure.savefig(histogram_path, dpi=150)
    plt.close(figure)

    metrics["outputs"] = {
        "predictions": {
            "path": str(predictions_path),
            "sha256": sha256_file(predictions_path),
        },
        "metrics": {"path": str(metrics_path)},
        "histogram": {
            "path": str(histogram_path),
            "sha256": sha256_file(histogram_path),
        },
    }
    atomic_write_json(metrics_path, metrics)
    metrics["outputs"]["metrics"]["sha256"] = sha256_file(metrics_path)
    if split == "test":
        atomic_write_json(
            marker_path,
            {
                "schema_version": "fit3d_pairwise_test_claim_v1",
                "status": "complete",
                "metadata": metadata,
                "outputs": metrics["outputs"],
            },
        )
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=ALL_CONDITIONS)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument(
        "--ntu-checkpoint",
        type=Path,
        default=Path("checkpoints/ctrgcn_ntu_xsub.pt"),
    )
    parser.add_argument(
        "--skeletongcl-checkpoint",
        type=Path,
        default=Path("checkpoints/ctrgcn_ntu_skeletongcl_best.pt"),
    )
    parser.add_argument("--trained-checkpoint", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--authorize-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    family = (
        BASELINES[args.condition]
        if args.condition in BASELINES
        else CONDITIONS[args.condition].checkpoint_family
    )
    backbone = (
        args.ntu_checkpoint if family == "ntu" else args.skeletongcl_checkpoint
    )
    result = evaluate_condition(
        condition=args.condition,
        split=args.split,
        artifacts_root=args.artifacts_root.resolve(),
        config_path=args.config.resolve(),
        pair_csv=args.pairs.resolve(),
        backbone_checkpoint=backbone.resolve(),
        trained_checkpoint=(
            args.trained_checkpoint.resolve()
            if args.trained_checkpoint is not None
            else None
        ),
        output_root=args.output_root.resolve(),
        device=torch.device(device_name),
        batch_size=args.batch_size,
        authorize_test=args.authorize_test,
        resume=args.resume,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
