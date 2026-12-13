"""Controlled, bone-length-preserving movement deviations for NTU-25 skeletons.

Used by the repetition skeleton rules (joint angles, active/passive roles) and to
inject one known error into a clean repetition in joint-angle space when measuring
rule detection.

Error taxonomy follows EGPA (Error-Guided Pose Augmentation, arXiv 2506.09833):
range of motion (E1), posture offset (E2), left/right asymmetry (E3) and
compensation (E4). Active/passive angle selection follows AIFit (CVPR 2021):
angles whose motion energy is high are "active". The angle-space formulation,
tolerances and the score mapping are this project's own design.

All functions work on one repetition ``rep`` of shape ``(T, 25, 3)`` in the
root-centred MediaPipe-NTU coordinates stored by the Fit3D window builder.
Deviations are deterministic given a :class:`DeviationSpec`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


# NTU-25 kinematic tree (child -> parent); joint 0 (spine base) is the root.
NTU_PARENTS = {
    1: 0, 20: 1, 2: 20, 3: 2,
    4: 20, 5: 4, 6: 5, 7: 6, 21: 7, 22: 6,
    8: 20, 9: 8, 10: 9, 11: 10, 23: 11, 24: 10,
    12: 0, 13: 12, 14: 13, 15: 14,
    16: 0, 17: 16, 18: 17, 19: 18,
}

# name -> (centre joint, proximal point, distal point, side)
ANGLES: dict[str, tuple[int, int, int, str]] = {
    "l_elbow": (5, 4, 6, "l"),
    "r_elbow": (9, 8, 10, "r"),
    "l_shoulder": (4, 20, 5, "l"),
    "r_shoulder": (8, 20, 9, "r"),
    "l_hip": (12, 1, 13, "l"),
    "r_hip": (16, 1, 17, "r"),
    "l_knee": (13, 12, 14, "l"),
    "r_knee": (17, 16, 18, "r"),
}
TRUNK = "trunk"
# Temporal layout of the Fit3D phase windows (fold_config.json "temporal").
DEFAULT_PHASE_STARTS = (0, 16, 32, 48, 64)
REPETITION_FRAMES = 128
WINDOW_FRAMES = 64
ERROR_TYPES = ("E1", "E2", "E3", "E4")
# Severity d = deviation / tolerance; score = exp(-d).
TOLERANCE = {"E1": 0.25, "E2": 15.0, "E3": 0.25, "E4": 15.0}
MAX_SEVERITY = 2.3
MIN_ACTIVE_EXCURSION_DEG = 20.0
ACTIVE_ENERGY_RATIO = 0.5
ACTIVE_ACTION_RATIO = 0.6
MIRROR_RATIO = 0.6
_EPS = 1e-8


def _children() -> dict[int, list[int]]:
    tree: dict[int, list[int]] = {}
    for child, parent in NTU_PARENTS.items():
        tree.setdefault(parent, []).append(child)
    return tree


_CHILDREN = _children()


def subtree(joint: int) -> list[int]:
    """All descendants of ``joint`` (excluding itself)."""

    out, stack = [], list(_CHILDREN.get(joint, []))
    while stack:
        node = stack.pop()
        out.append(node)
        stack.extend(_CHILDREN.get(node, []))
    return sorted(out)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > _EPS)


def joint_angles(rep: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame angles in degrees for :data:`ANGLES` and the trunk tilt."""

    rep = np.asarray(rep, dtype=np.float64)
    out = {}
    for name, (c, a, b, _side) in ANGLES.items():
        u, v = _unit(rep[:, a] - rep[:, c]), _unit(rep[:, b] - rep[:, c])
        out[name] = np.degrees(np.arccos(np.clip(np.sum(u * v, axis=-1), -1.0, 1.0)))
    up = _unit(rep[:, 20] - rep[:, 0])
    vertical = _vertical_axis(rep)
    out[TRUNK] = np.degrees(np.arccos(np.clip(up @ vertical, -1.0, 1.0)))
    return out


def _valid_frames(rep: np.ndarray) -> np.ndarray:
    return np.abs(rep).reshape(len(rep), -1).sum(axis=1) > _EPS


def _vertical_axis(rep: np.ndarray) -> np.ndarray:
    """Mean spine direction over valid frames (image y points down, so data-driven)."""

    valid = _valid_frames(rep)
    spine = rep[valid, 20] - rep[valid, 0] if valid.any() else np.array([[0.0, -1.0, 0.0]])
    axis = _unit(spine.mean(axis=0))
    return axis if np.linalg.norm(axis) > _EPS else np.array([0.0, -1.0, 0.0])


def _lateral_axis(rep: np.ndarray) -> np.ndarray:
    valid = _valid_frames(rep)
    hips = rep[valid, 16] - rep[valid, 12] if valid.any() else np.array([[1.0, 0.0, 0.0]])
    axis = _unit(hips.mean(axis=0))
    return axis if np.linalg.norm(axis) > _EPS else np.array([1.0, 0.0, 0.0])


def _rotate(points: np.ndarray, centre: np.ndarray, axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rodrigues rotation of (T, J, 3) points about per-frame ``axis`` through ``centre``."""

    k = axis[:, None, :]
    p = points - centre[:, None, :]
    cos, sin = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    rotated = p * cos + np.cross(k, p) * sin + k * np.sum(k * p, axis=-1, keepdims=True) * (1 - cos)
    return rotated + centre[:, None, :]


def _bend_axis(rep: np.ndarray, name: str) -> np.ndarray:
    """Per-frame bending-plane normal; degenerate frames reuse the nearest valid normal."""

    c, a, b, _side = ANGLES[name]
    normal = np.cross(rep[:, a] - rep[:, c], rep[:, b] - rep[:, c])
    norm = np.linalg.norm(normal, axis=-1)
    good = norm > 1e-4 * max(float(np.max(norm)), _EPS)
    if not good.any():
        fallback = _lateral_axis(rep)
        return np.repeat(fallback[None], len(rep), axis=0)
    normal = _unit(normal)
    idx = np.where(good)[0]
    nearest = idx[np.abs(np.arange(len(rep))[:, None] - idx[None, :]).argmin(axis=1)]
    return normal[nearest]


def change_angle(rep: np.ndarray, name: str, delta_deg: np.ndarray) -> np.ndarray:
    """Open (+) or close (-) a joint angle by ``delta_deg`` per frame, keeping bone lengths."""

    out = np.array(rep, dtype=np.float64, copy=True)
    delta = np.radians(np.broadcast_to(np.asarray(delta_deg, dtype=np.float64), (len(rep),)))
    if name == TRUNK:
        joints = [1, *subtree(1)]
        axis = np.repeat(_lateral_axis(out)[None], len(out), axis=0)
        out[:, joints] = _rotate(out[:, joints], out[:, 0], axis, delta)
    else:
        c = ANGLES[name][0]
        axis = _bend_axis(out, name)
        joints = subtree(c)  # the distal point and everything it carries
        out[:, joints] = _rotate(out[:, joints], out[:, c], axis, delta)
    valid = _valid_frames(np.asarray(rep))
    out[~valid] = np.asarray(rep, dtype=np.float64)[~valid]
    return out


def angle_roles(rep: np.ndarray) -> tuple[list[str], list[str]]:
    """AIFit-style active/passive split by motion energy (sum of |dθ|)."""

    angles = joint_angles(rep)
    valid = _valid_frames(rep)
    energy, excursion = {}, {}
    for name, values in angles.items():
        v = values[valid] if valid.sum() > 1 else values
        energy[name] = float(np.abs(np.diff(v)).sum())
        excursion[name] = float(np.ptp(v)) if v.size else 0.0
    top = max(energy.values()) if energy else 0.0
    active = [
        n for n in ANGLES
        if top > 0 and energy[n] >= ACTIVE_ENERGY_RATIO * top and excursion[n] >= MIN_ACTIVE_EXCURSION_DEG
    ]
    passive = [n for n in (*ANGLES, TRUNK) if n not in active]
    return active, passive


def angle_range(rep: np.ndarray) -> dict[str, float]:
    """Robust per-angle excursion: 5th-95th percentile range over valid frames (degrees)."""

    valid = _valid_frames(rep)
    out = {}
    for name, values in joint_angles(rep).items():
        v = values[valid] if valid.sum() > 1 else values
        out[name] = float(np.percentile(v, 95) - np.percentile(v, 5)) if v.size else 0.0
    return out


def action_angle_roles(reps: list[np.ndarray]) -> tuple[list[str], list[str]]:
    """Per-action active/passive split from many clean repetitions (e.g. train-only, front camera).

    Single MediaPipe repetitions are noisy and view dependent, so roles are fixed per
    action from the median excursion over repetitions and shared by every camera.
    """

    if not reps:
        raise ValueError("action_angle_roles needs at least one repetition")
    ranges = [angle_range(rep) for rep in reps]
    median = {name: float(np.median([r[name] for r in ranges])) for name in ranges[0]}
    top = max(median[n] for n in ANGLES)
    active = {
        n for n in ANGLES
        if median[n] >= ACTIVE_ACTION_RATIO * top and median[n] >= MIN_ACTIVE_EXCURSION_DEG
    }
    # Bilateral movements: keep the mirrored angle when it moves comparably.
    for name in list(active):
        mirror = ("r_" if name.startswith("l_") else "l_") + name[2:]
        if median[mirror] >= MIRROR_RATIO * median[name] and median[mirror] >= MIN_ACTIVE_EXCURSION_DEG:
            active.add(mirror)
    ordered = [n for n in ANGLES if n in active]
    passive = [n for n in (*ANGLES, TRUNK) if n not in active]
    return ordered, passive


@dataclass(frozen=True)
class DeviationSpec:
    """One injected error. ``severity`` is in tolerance units; score = exp(-severity)."""

    error: str
    severity: float
    angles: tuple[str, ...]
    sign: int = 1
    driver: str = ""

    def __post_init__(self) -> None:
        if self.error not in ERROR_TYPES:
            raise ValueError(f"Unknown deviation error {self.error!r}")
        if not 0.0 <= self.severity <= MAX_SEVERITY + 1e-9:
            raise ValueError(f"Deviation severity out of range: {self.severity}")
        unknown = [a for a in self.angles if a not in ANGLES and a != TRUNK]
        if not self.angles or unknown:
            raise ValueError(f"Invalid deviation angles: {self.angles}")
        if self.sign not in (-1, 1):
            raise ValueError("Deviation sign must be +1 or -1")
        if self.error == "E4" and self.driver not in ANGLES:
            raise ValueError("E4 compensation needs an active driver angle")

    @property
    def score(self) -> float:
        return score_from_severity(self.severity)

    def to_key(self) -> str:
        parts = [self.error, f"d={self.severity:.4f}", "a=" + "+".join(self.angles), f"s={self.sign}"]
        if self.driver:
            parts.append(f"drv={self.driver}")
        return ":".join(parts)

    @classmethod
    def from_key(cls, key: str) -> "DeviationSpec":
        error, *fields = key.split(":")
        values = dict(field.split("=", 1) for field in fields)
        return cls(
            error=error,
            severity=float(values["d"]),
            angles=tuple(values["a"].split("+")),
            sign=int(values.get("s", "1")),
            driver=values.get("drv", ""),
        )


def score_from_severity(severity: float) -> float:
    return float(math.exp(-float(severity)))


def apply_deviation(rep: np.ndarray, spec: DeviationSpec) -> np.ndarray:
    """Inject ``spec`` into a clean repetition (T, 25, 3)."""

    rep = np.asarray(rep, dtype=np.float64)
    if spec.severity == 0.0:
        return rep.copy()
    out = rep
    angles = joint_angles(rep)
    valid = _valid_frames(rep)
    first = int(np.argmax(valid)) if valid.any() else 0
    if spec.error in ("E1", "E3"):
        # θ'(t) = θ0 + α(θ(t) − θ0): shrink the excursion from the start pose.
        alpha = 1.0 - spec.severity * TOLERANCE[spec.error]
        for name in spec.angles:
            theta = angles[name]
            out = change_angle(out, name, (alpha - 1.0) * (theta - theta[first]))
    elif spec.error == "E2":
        offset = spec.sign * spec.severity * TOLERANCE["E2"]
        for name in spec.angles:
            out = change_angle(out, name, np.full(len(rep), offset))
    else:  # E4: a passive angle moves along with the main (driver) movement.
        driver = angles[spec.driver] - angles[spec.driver][first]
        peak = float(np.max(np.abs(driver[valid]))) if valid.any() else 0.0
        progress = driver / peak if peak > _EPS else np.zeros_like(driver)
        amplitude = spec.sign * spec.severity * TOLERANCE["E4"]
        for name in spec.angles:
            out = change_angle(out, name, amplitude * np.abs(progress))
    return out


def sample_deviation(
    rep: np.ndarray,
    rng: np.random.Generator,
    error: str | None = None,
    roles: tuple[list[str], list[str]] | None = None,
) -> DeviationSpec:
    """Draw one applicable deviation with severity ~ U(0.05, MAX_SEVERITY].

    ``roles`` (active, passive) should come from :func:`action_angle_roles`; the
    per-repetition :func:`angle_roles` fallback is only for synthetic tests.
    """

    active, passive = roles if roles is not None else angle_roles(rep)
    options = [e for e in ERROR_TYPES if e == "E2" or active]
    if error is not None:
        if error not in options:
            raise ValueError(f"Error {error} not applicable: repetition has no active angle")
        options = [error]
    chosen = options[int(rng.integers(len(options)))]
    severity = float(rng.uniform(0.05, MAX_SEVERITY))
    angles_now = joint_angles(rep)
    if chosen == "E1":
        return DeviationSpec("E1", severity, tuple(active))
    if chosen == "E3":
        side = "l" if rng.random() < 0.5 else "r"
        sided = tuple(a for a in active if ANGLES[a][3] == side) or (active[0],)
        return DeviationSpec("E3", severity, sided)
    target = passive[int(rng.integers(len(passive)))] if passive else TRUNK
    mean = float(np.mean(angles_now[target]))
    # Straight joints can only bend; the trunk always leans further away from vertical.
    sign = -1 if (target != TRUNK and mean > 150.0) else (1 if target == TRUNK else (1 if rng.random() < 0.5 else -1))
    if chosen == "E2":
        return DeviationSpec("E2", severity, (target,), sign=sign)
    driver = active[int(rng.integers(len(active)))]
    return DeviationSpec("E4", severity, (target,), sign=sign, driver=driver)


def windows_to_repetition(windows: np.ndarray, phase_starts: tuple[int, ...], frames: int) -> np.ndarray:
    """(P, 3, W, 25, 1) phase windows -> (frames, 25, 3) repetition."""

    windows = np.asarray(windows)
    rep = np.zeros((frames, 25, 3), dtype=np.float64)
    filled = np.zeros(frames, dtype=bool)
    width = windows.shape[2]
    for phase, start in enumerate(phase_starts):
        rep[start:start + width] = windows[phase, :, :, :, 0].transpose(1, 2, 0)
        filled[start:start + width] = True
    if not filled.all():
        raise ValueError("Phase windows do not cover the whole repetition")
    return rep


def repetition_to_windows(rep: np.ndarray, phase_starts: tuple[int, ...], width: int) -> np.ndarray:
    """(T, 25, 3) repetition -> (P, 3, W, 25, 1) phase windows."""

    return np.stack(
        [np.asarray(rep[s:s + width]).transpose(2, 0, 1)[..., None] for s in phase_starts]
    ).astype(np.float32)
