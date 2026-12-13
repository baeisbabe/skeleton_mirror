"""Native-Vicon geometry distances and calibrated proxy scoring."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Mapping

import numpy as np


EPSILON = 1e-8
COMPONENTS = ("pos", "bone", "angle", "vel")
WEIGHTS = {"pos": 0.30, "bone": 0.25, "angle": 0.30, "vel": 0.15}


def derive_angle_triplets(
    limbs: Iterable[Iterable[int]],
) -> tuple[tuple[int, int, int], ...]:
    """Derive joint-angle triplets from pairs of edges incident on one joint."""

    adjacency: dict[int, set[int]] = {}
    for limb in limbs:
        try:
            left, right = limb
        except (TypeError, ValueError) as exc:
            raise ValueError("Each Vicon limb must contain exactly two joints") from exc
        left_index = int(left)
        right_index = int(right)
        if left_index == right_index:
            raise ValueError("Vicon limbs may not contain self edges")
        adjacency.setdefault(left_index, set()).add(right_index)
        adjacency.setdefault(right_index, set()).add(left_index)

    triplets: list[tuple[int, int, int]] = []
    for center in sorted(adjacency):
        for left, right in combinations(sorted(adjacency[center]), 2):
            triplets.append((left, center, right))
    return tuple(triplets)


def normalize_vicon(
    sequence: np.ndarray,
    schema: Mapping[str, object],
) -> np.ndarray:
    """Root-center, scale, and apply the audited dataset-wide axis transform."""

    try:
        values = np.asarray(sequence, dtype=np.float64)
        joint_count = int(schema["joint_count"])
        root = int(schema["root_index"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid native Vicon schema: {exc}") from exc
    if values.ndim != 3 or values.shape[1:] != (joint_count, 3):
        raise ValueError(
            f"Expected native Vicon shape (T,{joint_count},3), got {values.shape}"
        )
    if values.shape[0] < 2:
        raise ValueError("Native Vicon sequence must contain at least two frames")
    if not 0 <= root < joint_count:
        raise ValueError(
            f"Vicon root_index is outside [0,{joint_count}): {root}"
        )
    if not np.isfinite(values).all():
        raise ValueError("Native Vicon sequence contains non-finite values")

    try:
        axis = np.asarray(schema["axis_transform"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Vicon axis transform: {exc}") from exc
    if axis.shape != (3, 3):
        raise ValueError(
            f"Expected Vicon axis transform shape (3,3), got {axis.shape}"
        )
    if not np.isfinite(axis).all():
        raise ValueError("Vicon axis transform contains non-finite values")

    centered = values - values[:, root : root + 1]
    non_root = np.delete(centered, root, axis=1)
    scale = float(np.median(np.linalg.norm(non_root, axis=-1)))
    if not np.isfinite(scale) or scale <= EPSILON:
        raise ValueError("Native Vicon normalization scale is zero")
    return (centered / scale) @ axis.T


def _unit_vectors(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(
        values,
        norms,
        out=np.zeros_like(values, dtype=np.float64),
        where=norms > EPSILON,
    )


def _validated_limbs(
    schema: Mapping[str, object],
    joint_count: int,
) -> tuple[tuple[int, int], ...]:
    try:
        raw_limbs = schema["limbs"]
        limbs = tuple(tuple(int(value) for value in limb) for limb in raw_limbs)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid native Vicon limbs: {exc}") from exc
    if not limbs:
        raise ValueError("Native Vicon schema contains no limbs")
    if any(len(limb) != 2 for limb in limbs):
        raise ValueError("Each Vicon limb must contain exactly two joints")
    for left, right in limbs:
        if not (0 <= left < joint_count and 0 <= right < joint_count):
            raise ValueError(f"Vicon limb index is outside [0,{joint_count})")
        if left == right:
            raise ValueError("Vicon limbs may not contain self edges")
    return limbs


def _angles(
    sequence: np.ndarray,
    triplets: tuple[tuple[int, int, int], ...],
) -> np.ndarray:
    if not triplets:
        raise ValueError("Native Vicon limb graph produces no joint angles")
    result = []
    for left, center, right in triplets:
        first = _unit_vectors(sequence[:, left] - sequence[:, center])
        second = _unit_vectors(sequence[:, right] - sequence[:, center])
        cosine = np.sum(first * second, axis=-1)
        result.append(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return np.stack(result, axis=1)


def component_distances(
    reference: np.ndarray,
    candidate: np.ndarray,
    schema: Mapping[str, object],
) -> dict[str, float]:
    """Compute the four approved distances in normalized native Vicon space."""

    ref = normalize_vicon(reference, schema)
    cand = normalize_vicon(candidate, schema)
    if ref.shape != cand.shape:
        raise ValueError(f"Native Vicon pair shape mismatch: {ref.shape} != {cand.shape}")

    limbs = _validated_limbs(schema, ref.shape[1])
    ref_bone_vectors = np.stack(
        [ref[:, right] - ref[:, left] for left, right in limbs],
        axis=1,
    )
    cand_bone_vectors = np.stack(
        [cand[:, right] - cand[:, left] for left, right in limbs],
        axis=1,
    )
    ref_bones = _unit_vectors(ref_bone_vectors)
    cand_bones = _unit_vectors(cand_bone_vectors)
    both_degenerate = (
        np.linalg.norm(ref_bone_vectors, axis=-1) <= EPSILON
    ) & (
        np.linalg.norm(cand_bone_vectors, axis=-1) <= EPSILON
    )
    triplets = derive_angle_triplets(limbs)
    ref_angles = _angles(ref, triplets)
    cand_angles = _angles(cand, triplets)
    ref_velocity = np.diff(ref, axis=0)
    cand_velocity = np.diff(cand, axis=0)

    values = {
        "pos": float(np.mean(np.linalg.norm(ref - cand, axis=-1))),
        "bone": float(
            np.mean(
                np.where(
                    both_degenerate,
                    0.0,
                    np.clip(
                        1.0 - np.sum(ref_bones * cand_bones, axis=-1),
                        0.0,
                        2.0,
                    ),
                )
            )
        ),
        "angle": float(np.mean(np.abs(ref_angles - cand_angles))),
        "vel": float(
            np.mean(np.linalg.norm(ref_velocity - cand_velocity, axis=-1))
        ),
    }
    if any(not np.isfinite(value) or value < 0.0 for value in values.values()):
        raise ValueError("Native Vicon component distances must be finite and non-negative")
    return values


def fit_calibration(
    records: Iterable[Mapping[str, float]],
) -> dict[str, float]:
    """Fit per-component non-zero median scales from train-only distances."""

    rows = list(records)
    scales: dict[str, float] = {}
    for name in COMPONENTS:
        try:
            all_values = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid calibration distance for {name}: {exc}") from exc
        if not np.isfinite(all_values).all():
            raise ValueError("Calibration distances must be finite and non-negative")
        if np.any(all_values < 0.0):
            raise ValueError("Calibration distances must be finite and non-negative")
        non_zero = all_values[all_values > EPSILON]
        if non_zero.size == 0:
            raise ValueError(f"No non-zero calibration distances for {name}")
        scales[name] = float(np.median(non_zero))
    return scales


def score_components(
    raw: Mapping[str, float],
    calibration: Mapping[str, float],
) -> dict[str, float]:
    """Normalize component distances and map their weighted total with exp(-D)."""

    try:
        raw_values = {name: float(raw[name]) for name in COMPONENTS}
        scales = {name: float(calibration[name]) for name in COMPONENTS}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid proxy component mapping: {exc}") from exc
    if any(not np.isfinite(value) for value in raw_values.values()):
        raise ValueError("Proxy component distances must be finite")
    if any(value < 0.0 for value in raw_values.values()):
        raise ValueError("Proxy component distances must be non-negative")
    if any(not np.isfinite(value) for value in scales.values()):
        raise ValueError("Proxy calibration scales must be finite and positive")
    if any(value <= EPSILON for value in scales.values()):
        raise ValueError("Proxy calibration scales must be positive")

    normalized = {
        name: raw_values[name] / scales[name]
        for name in COMPONENTS
    }
    total = float(sum(WEIGHTS[name] * normalized[name] for name in COMPONENTS))
    score = float(np.exp(-total))
    if not np.isfinite(total) or not np.isfinite(score):
        raise ValueError("Proxy score must be finite")
    if not 0.0 < score <= 1.0:
        raise ValueError("Proxy score is outside (0,1]")
    return {
        **{f"d_{name}_raw": raw_values[name] for name in COMPONENTS},
        **{f"d_{name}_normalized": normalized[name] for name in COMPONENTS},
        "d_total": total,
        "proxy_score": score,
    }
