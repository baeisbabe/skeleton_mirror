"""Model-input normalization for NTU-25 skeleton windows shaped (3, T, 25, 1).

Project MediaPipe windows hold ``pose_landmarks`` image coordinates (x right,
y down, z depth away from the camera) centred on the hip joint. The frozen
SkeletonGCL encoders were pretrained on NTU Kinect camera space (x towards the
sensor's left, y up, z away, metres).

``root_only``: legacy contract used by the deployed checkpoint; the window is
returned unchanged (cache windows are already root-centred).

``root_only_ntu_axes``: subtract joint 0 per frame, then rotate 180 degrees
about z (negate x and y) into NTU axes. A rotation keeps body handedness, so
the left shoulder stays a left shoulder.

``body_scale_v2``: ``root_only_ntu_axes`` followed by a per-window body scale.
``s[t] = |J4 - J8|_xy + |J20 - J0|_xy`` (shoulder width + hip-to-shoulder-centre,
image-plane x/y only because MediaPipe depth is noisy); the window is multiplied
by ``NTU_REFERENCE_SCALE / median(s[valid])`` so inputs keep the magnitude the
frozen encoder saw during NTU pretraining. x and y must share one unit: the
caller corrects non-square frames before normalizing (Fit3D video is assumed
square).

``body_scale_v1`` (divide to scale 1, x/y/z scale) was retired before any run
because it moved inputs away from the NTU magnitude and kept image y-down axes.
"""

from __future__ import annotations

import numpy as np


INPUT_NORMALIZATIONS = ("root_only", "root_only_ntu_axes", "body_scale_v2")
ROOT, LEFT_SHOULDER, RIGHT_SHOULDER, SHOULDER_CENTER = 0, 4, 8, 20
MIN_VALID_FRAMES = 32
MIN_SCALE = 1e-6
NTU_AXES_SIGN = np.array([-1.0, -1.0, 1.0], dtype=np.float32)
# Median over NTU60 X-Sub train samples (40,143 of 40,209 with >= 32 valid frames,
# first person) of each sample's median 2D shoulder-width + torso scale; computed
# from data/ntu/NTU60_CS.npz on 2026-11-12 (p5 0.521, p95 0.837).
NTU_REFERENCE_SCALE = 0.6999


def normalize_input_normalization(name: str | None) -> str:
    """Missing values mean the legacy ``root_only`` contract."""

    value = "root_only" if name is None else str(name)
    if value not in INPUT_NORMALIZATIONS:
        raise ValueError(
            f"Unknown input normalization: {value}; expected one of {INPUT_NORMALIZATIONS}"
        )
    return value


def normalize_window(window: np.ndarray, mode: str) -> np.ndarray:
    """Return a normalized float32 copy; never modifies ``window``."""

    mode = normalize_input_normalization(mode)
    array = np.array(window, dtype=np.float32, copy=True)
    if array.ndim != 4 or array.shape[0] != 3 or array.shape[2] != 25 or array.shape[3] != 1:
        raise ValueError(f"Expected window shape (3,T,25,1), got {array.shape}")
    if mode == "root_only":
        return array

    frames = array[:, :, :, 0].transpose(1, 2, 0)  # (T, 25, 3)
    centred = (frames - frames[:, ROOT : ROOT + 1, :]) * NTU_AXES_SIGN
    if mode == "root_only_ntu_axes":
        return centred.transpose(2, 0, 1)[:, :, :, None].astype(np.float32)

    finite = np.isfinite(frames).all(axis=(1, 2))
    nonzero = np.abs(np.nan_to_num(frames)).sum(axis=(1, 2)) > 0.0
    planar = centred[:, :, :2]
    with np.errstate(invalid="ignore"):
        scale = np.linalg.norm(
            planar[:, LEFT_SHOULDER] - planar[:, RIGHT_SHOULDER], axis=1
        ) + np.linalg.norm(planar[:, SHOULDER_CENTER] - planar[:, ROOT], axis=1)
    valid = finite & nonzero & np.isfinite(scale) & (scale > MIN_SCALE)
    if int(valid.sum()) < MIN_VALID_FRAMES:
        raise ValueError(
            f"{mode} needs at least {MIN_VALID_FRAMES} valid frames, "
            f"got {int(valid.sum())}"
        )
    body_scale = float(np.median(scale[valid]))
    result = np.zeros_like(centred)
    result[valid] = centred[valid] * (NTU_REFERENCE_SCALE / body_scale)
    return result.transpose(2, 0, 1)[:, :, :, None].astype(np.float32)
