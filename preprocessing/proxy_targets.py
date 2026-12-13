from __future__ import annotations

import numpy as np


TARGET_TRANSFORMS = ("raw", "sqrt")


def normalize_target_transform(name: str) -> str:
    normalized = str(name).strip().lower()
    if normalized not in TARGET_TRANSFORMS:
        raise ValueError(
            f"Unknown target transform: {name!r}; "
            f"expected one of {TARGET_TRANSFORMS}"
        )
    return normalized


def transform_proxy_scores(values: np.ndarray, transform: str) -> np.ndarray:
    mode = normalize_target_transform(transform)
    scores = np.asarray(values, dtype=np.float64)
    if np.any(~np.isfinite(scores)) or np.any(
        (scores < 0.0) | (scores > 1.0)
    ):
        raise ValueError("Proxy scores must be finite and within [0, 1]")
    return scores.copy() if mode == "raw" else np.sqrt(scores)


def transform_proxy_score(value: float, transform: str) -> float:
    values = np.asarray([value], dtype=np.float64)
    return float(transform_proxy_scores(values, transform)[0])


def restore_proxy_scores(values: np.ndarray, transform: str) -> np.ndarray:
    mode = normalize_target_transform(transform)
    scores = np.asarray(values, dtype=np.float64)
    if np.any(~np.isfinite(scores)):
        raise ValueError("Predicted proxy scores must be finite")
    clipped = np.clip(scores, 0.0, 1.0)
    return clipped.copy() if mode == "raw" else np.square(clipped)
