"""Offline regression and ranking metrics shared by training/evaluation."""
from __future__ import annotations
import math
from typing import Iterable
import numpy as np
from scipy.stats import kendalltau, spearmanr

def grouped_spearman(
    targets: Iterable[float],
    scores: Iterable[float],
    groups: Iterable[str],
) -> dict[str, float | int]:
    target_values = list(targets)
    score_values = list(scores)
    group_values = list(groups)
    if not (len(target_values) == len(score_values) == len(group_values)):
        raise ValueError("Grouped Spearman inputs must have matching lengths")
    grouped_indices: dict[str, list[int]] = {}
    for index, group in enumerate(group_values):
        grouped_indices.setdefault(group, []).append(index)
    correlations: list[float] = []
    skipped = 0
    for group in sorted(grouped_indices):
        indices = grouped_indices[group]
        if len(indices) < 2:
            skipped += 1
            continue
        group_targets = np.asarray([target_values[index] for index in indices])
        group_scores = np.asarray([score_values[index] for index in indices])
        if np.unique(group_targets).size < 2 or np.unique(group_scores).size < 2:
            skipped += 1
            continue
        correlation = float(spearmanr(group_targets, group_scores).statistic)
        if not math.isfinite(correlation):
            skipped += 1
            continue
        correlations.append(correlation)
    return {
        "macro": float(np.mean(correlations)) if correlations else -1.0,
        "valid_groups": len(correlations),
        "skipped_groups": skipped,
        "total_groups": len(grouped_indices),
    }


def _finite_correlation(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def regression_metrics(
    *,
    targets: Iterable[float],
    predictions: Iterable[float],
    smooth_l1: float,
) -> dict[str, float | int | None]:
    target = np.asarray(list(targets), dtype=np.float64)
    prediction = np.asarray(list(predictions), dtype=np.float64)
    if target.ndim != 1 or target.size == 0 or target.shape != prediction.shape:
        raise ValueError("Regression metric inputs must be matching non-empty vectors")
    error = prediction - target
    spearman = (
        float(spearmanr(target, prediction).statistic)
        if target.size >= 2
        else math.nan
    )
    kendall = (
        float(kendalltau(target, prediction).statistic)
        if target.size >= 2
        else math.nan
    )
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "smooth_l1": float(smooth_l1),
        "bias": float(np.mean(error)),
        "spearman": _finite_correlation(spearman),
        "kendall": _finite_correlation(kendall),
        "r_squared": coefficient_of_determination(target, prediction),
        "count": int(target.size),
    }


def coefficient_of_determination(
    targets: Iterable[float],
    predictions: Iterable[float],
) -> float | None:
    target = np.asarray(list(targets), dtype=np.float64)
    prediction = np.asarray(list(predictions), dtype=np.float64)
    if target.ndim != 1 or target.size == 0 or target.shape != prediction.shape:
        raise ValueError("R-squared inputs must be matching non-empty vectors")
    if np.any(~np.isfinite(target)) or np.any(~np.isfinite(prediction)):
        raise ValueError("R-squared inputs must be finite")
    denominator = float(np.sum(np.square(target - np.mean(target))))
    if denominator <= np.finfo(np.float64).eps:
        return None
    numerator = float(np.sum(np.square(target - prediction)))
    return float(1.0 - numerator / denominator)
