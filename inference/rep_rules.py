"""Repetition-level skeleton rules: what to fix, from joint angles (plan S5, rule branch).

Replaces, in repetition mode, the frame-level ``exercise_structure_score`` of
``inference/structure_scoring.py`` (kept for the window mode). The learned model
says *how similar* the repetition is to the coach; these rules say *what* differs.

Reference choice comes from a Fit3D quick check:
two correct people differ in posture about as much as a 15-30 degree error, and
their range of motion differs a lot too, so

* **range vs coach** - mean shortfall of the active (moving) angles against the
  coach repetitions; a wide dead zone only catches clearly too-small movements
  (a clearly too-small repetition is also kept out of the personal baseline);
* **range vs self** - per active angle against the user's first repetitions;
  catches a one-sided or shrinking movement;
* **posture vs self** - per passive angle (should stay put) against the user's
  first repetitions; the trunk is measured in the image plane (side lean and
  forward/back foreshortening) because MediaPipe depth is unreliable.

Limitation: an error the user makes from the very first repetition is part of the
personal baseline and is only caught by the coarse range-vs-coach check.

Active/passive angles come from the coach template (AIFit-style motion energy).
Each check maps an excess over a dead zone to ``100 * exp(-excess / tolerance)``
with the deviation_v1 tolerances (25% of range, 15 degrees). Dead zones are about
the 90th percentile of the same quantity on clean Fit3D repetitions (front camera,
8 subjects, no error labels used).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from inference.rep_scoring import resample
from preprocessing.skeleton_perturbation import (
    ANGLES,
    TOLERANCE,
    TRUNK,
    action_angle_roles,
    angle_range,
    joint_angles,
)

ANGLE_LABELS = {
    "l_elbow": "左手肘",
    "r_elbow": "右手肘",
    "l_shoulder": "左肩",
    "r_shoulder": "右肩",
    "l_hip": "左髖",
    "r_hip": "右髖",
    "l_knee": "左膝",
    "r_knee": "右膝",
    TRUNK: "軀幹",
}

RANGE_TOLERANCE = TOLERANCE["E1"]        # 25% of the reference range per severity unit
POSTURE_TOLERANCE_DEG = TOLERANCE["E2"]  # 15 degrees per severity unit
# Shortfall = 1 - user range / reference range; doing *more* is never penalised.
COACH_RANGE_DEAD_ZONE = 0.35  # clean 90th pct of the mean shortfall vs another person: 0.33
SELF_RANGE_DEAD_ZONE = 0.30   # clean 90th pct of the worst-angle shortfall vs own baseline: 0.30
POSTURE_DEAD_ZONE_DEG = 14.0  # clean 90th pct of the worst passive joint-angle offset vs own baseline: 20.6
TRUNK_SIDE_DEAD_ZONE_DEG = 6.0   # clean 90th pct of the image-plane side-lean offset: 11.1
TRUNK_LEAN_DEAD_ZONE_DEG = 18.0  # clean 90th pct of the foreshortening lean: 22.8 (front camera, noisy)
# 2026-12-10: 3 reps with a per-frame median. The online segmenter often turns the
# set-up movement before the first repetition into a "repetition"; with a 2-rep mean
# that outlier became the personal baseline and every later repetition was flagged.
BASELINE_REPS = 3
# Compromise (rule benchmark sweep with the 3-rep median baseline, clean reps only for
# the false-alarm side): 60 flags ~18% of clean reps (45 with the old 2-rep mean baseline:
# 16%) and catches clear errors (50% range / 30 deg) 97-100% of the time, medium ones
# 23-34%. The score window also keeps issues that recur over the last repetitions.
FEEDBACK_THRESHOLD = 60.0
BASELINE_REJECT_BELOW = 45.0  # a repetition this far below the coach range is not used as baseline
RULE_FRAMES = 128

# Joints whose range of motion defines the exercise. Learning them from one coach video
# is unreliable (MediaPipe noise: the biceps-curl coach shows an 80 deg shoulder swing and
# a 26 deg left elbow), so known exercises are fixed here; others are still inferred.
EXERCISE_ACTIVE_JOINTS: dict[str, tuple[str, ...]] = {
    "dumbbell_biceps_curls": ("l_elbow", "r_elbow"),
    "dumbbell_hammer_curls": ("l_elbow", "r_elbow"),
    "dumbbell_curl_trifecta": ("l_elbow", "r_elbow"),
    "neutral_overhead_shoulder_press": ("l_elbow", "r_elbow", "l_shoulder", "r_shoulder"),
    "dumbbell_overhead_shoulder_press": ("l_elbow", "r_elbow", "l_shoulder", "r_shoulder"),
    "dumbbell_scaptions": ("l_shoulder", "r_shoulder"),
    "squat": ("l_hip", "r_hip", "l_knee", "r_knee"),
    "dumbbell_reverse_lunge": ("l_hip", "r_hip", "l_knee", "r_knee"),
}


def exercise_roles(exercise_type: str | None) -> tuple[list[str], list[str]] | None:
    """Fixed (active, passive) joints for a known exercise, else None (infer from the coach)."""

    active = EXERCISE_ACTIVE_JOINTS.get(str(exercise_type or ""))
    if active is None:
        return None
    return list(active), [n for n in (*ANGLES, TRUNK) if n not in active]

BASELINE_MAX_REJECTED = 3  # after this many too-small repetitions, accept the next one anyway


def _decay(excess: float, tolerance: float) -> float:
    return float(100.0 * np.exp(-max(0.0, float(excess)) / tolerance))


def shortfall(user_range: float, reference_range: float) -> float:
    if reference_range <= 1e-6:
        return 0.0
    return max(0.0, 1.0 - float(user_range) / float(reference_range))


def range_component(fraction_missing: float, dead_zone: float) -> float:
    return _decay(float(fraction_missing) - dead_zone, RANGE_TOLERANCE)


def posture_component(offset_deg: float, dead_zone: float = POSTURE_DEAD_ZONE_DEG) -> float:
    return _decay(abs(float(offset_deg)) - dead_zone, POSTURE_TOLERANCE_DEG)


def trunk_curves(rep: np.ndarray) -> np.ndarray:
    """(T, 25, 3) -> (2, T): image-plane side lean (degrees) and spine foreshortening ratio.

    MediaPipe depth (z) is unreliable (Fit3D front camera: the hip line can look
    rotated by ~50 degrees in depth), so the trunk is measured in the image plane
    only: the spine's angle from the image vertical (side lean), and the vertical
    spine length over the shoulder width, which shrinks when the user leans forward
    or back towards the camera. ``joint_angles``' trunk angle is not used because it
    is measured against the repetition's own mean spine and hides a held lean.
    """

    rep = np.asarray(rep, dtype=np.float64)
    spine = rep[:, 20, :2] - rep[:, 0, :2]
    side = np.degrees(np.arctan2(spine[:, 0], -spine[:, 1]))
    shoulders = np.linalg.norm(rep[:, 8, :2] - rep[:, 4, :2], axis=-1)
    ratio = np.divide(np.abs(spine[:, 1]), shoulders, out=np.zeros_like(shoulders), where=shoulders > 1e-8)
    return np.stack([side, ratio])


def trunk_offsets(curves: np.ndarray, baseline: np.ndarray) -> tuple[float, float, float]:
    """(side offset, forward/back lean, signed side) in degrees against the baseline curves."""

    side = curves[0] - baseline[0]
    ratio = np.divide(curves[1], baseline[1], out=np.ones_like(curves[1]), where=baseline[1] > 1e-8)
    lean = np.degrees(np.arccos(np.clip(ratio, 0.0, 1.0)))
    return float(np.abs(side).mean()), float(lean.mean()), float(side.mean())


def angle_curves(rep: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """(T, 25, 3) repetition -> (len(names), RULE_FRAMES) 3-D joint-angle curves in degrees.

    The trunk is handled by :func:`trunk_curves`; it is skipped here.
    """

    rep = resample(np.asarray(rep, dtype=np.float64), RULE_FRAMES).astype(np.float64)
    angles = joint_angles(rep)
    return np.stack([angles[n] for n in names if n != TRUNK]) if any(n != TRUNK for n in names) else np.zeros((0, RULE_FRAMES))


@dataclass
class CoachRangeProfile:
    """Active/passive angles and the median active-angle range of the coach repetitions."""

    active: tuple[str, ...]
    passive: tuple[str, ...]
    ranges: dict[str, float]

    @classmethod
    def from_reps(cls, coach_reps: Sequence[np.ndarray], roles: tuple[list[str], list[str]] | None = None):
        reps = [np.asarray(r, dtype=np.float64) for r in coach_reps if len(r) >= 2]
        if not reps:
            raise ValueError("CoachRangeProfile needs at least one coach repetition")
        active, passive = roles if roles is not None else action_angle_roles(reps)
        ranges = [angle_range(r) for r in reps]
        median = {n: float(np.median([r[n] for r in ranges])) for n in active}
        return cls(tuple(active), tuple(passive), median)


@dataclass
class RepRuleChecker:
    """Check each finished repetition; the first ``baseline_reps`` build the personal baseline.

    Once the baseline is complete, :meth:`check` no longer changes the checker.
    """

    coach: CoachRangeProfile
    baseline_reps: int = BASELINE_REPS
    _curves: list = field(default_factory=list)
    _trunk: list = field(default_factory=list)
    _ranges: list = field(default_factory=list)
    _rejected: int = 0

    @property
    def calibrated(self) -> bool:
        return len(self._curves) >= self.baseline_reps

    def check(self, rep: np.ndarray) -> dict[str, object]:
        rep = np.asarray(rep, dtype=np.float64)
        user_range = angle_range(rep)
        joints = [n for n in self.coach.passive if n != TRUNK]
        curves = angle_curves(rep, joints)
        trunk = trunk_curves(resample(rep, RULE_FRAMES).astype(np.float64))
        components: dict[str, float] = {}
        # (score, key, message) for every check; below FEEDBACK_THRESHOLD it is an issue,
        # otherwise a milder hint the score window may use when the grade is not the top grade.
        candidates: list[tuple[float, str, str]] = []
        range_scores: list[float] = []

        coach_score = None
        if self.coach.active:
            per_joint = {n: shortfall(user_range[n], self.coach.ranges[n]) for n in self.coach.active}
            missing = float(np.mean(list(per_joint.values())))
            coach_score = range_component(missing, COACH_RANGE_DEAD_ZONE)
            components["range_coach"] = coach_score
            range_scores.append(coach_score)
            # Name only the joints that actually fall short (at least the worst one).
            short = [n for n, v in sorted(per_joint.items(), key=lambda kv: -kv[1]) if v >= COACH_RANGE_DEAD_ZONE]
            short = short or [max(per_joint, key=per_joint.get)]
            candidates.append((coach_score, "range_coach", f"{joint_phrase(short)}動作幅度不夠，做到底"))

        posture_score = None
        if not self.calibrated:
            # A clearly incomplete repetition (e.g. the first one cut by the online
            # segmenter) would poison the baseline; skip it unless it keeps happening.
            if coach_score is None or coach_score >= BASELINE_REJECT_BELOW or self._rejected >= BASELINE_MAX_REJECTED:
                self._curves.append(curves)
                self._trunk.append(trunk)
                self._ranges.append({n: user_range[n] for n in self.coach.active})
            else:
                self._rejected += 1
        else:
            for name in self.coach.active:
                reference = float(np.median([r[name] for r in self._ranges]))
                score = range_component(shortfall(user_range[name], reference), SELF_RANGE_DEAD_ZONE)
                components[f"range_{name}"] = score
                range_scores.append(score)
                candidates.append((score, f"range_{name}", f"{ANGLE_LABELS[name]}幅度變小了，保持和前幾下一樣"))
            scores = []
            diff = curves - np.median(self._curves, axis=0) if len(joints) else np.zeros((0, RULE_FRAMES))
            for name, row in zip(joints, diff):
                offset = float(np.abs(row).mean())
                score = posture_component(offset)
                components[f"posture_{name}"] = score
                scores.append(score)
                candidates.append((score, *_posture_issue(name, float(row.mean()))))
            if TRUNK in self.coach.passive:
                side, lean, signed = trunk_offsets(trunk, np.median(self._trunk, axis=0))
                side_score = posture_component(side, TRUNK_SIDE_DEAD_ZONE_DEG)
                lean_score = posture_component(lean, TRUNK_LEAN_DEAD_ZONE_DEG)
                score = min(side_score, lean_score)
                components[f"posture_{TRUNK}"] = score
                scores.append(score)
                if lean_score <= side_score:
                    candidates.append((score, "trunk_lean", "上半身前傾或後仰，保持挺直"))
                else:
                    where = "右" if signed > 0 else "左"
                    candidates.append((score, f"trunk_side_{where}", f"身體往畫面{where}邊歪，回到正中"))
            posture_score = float(min(scores)) if scores else None

        # Worst check, so a one-sided problem is not averaged away by the good side.
        range_score = float(min(range_scores)) if range_scores else None
        parts = [s for s in (range_score, posture_score) if s is not None]
        issues = sorted(c for c in candidates if c[0] < FEEDBACK_THRESHOLD)
        hints = sorted(c for c in candidates if FEEDBACK_THRESHOLD <= c[0] < 100.0)
        return {
            "rule_score": float(np.mean(parts)) if parts else None,
            "range_score": range_score,
            "posture_score": posture_score,
            "components": components,
            "feedback": [message for _score, _key, message in issues],
            "issues": [{"key": key, "message": message} for _score, key, message in issues],
            "hints": [{"key": key, "message": message, "score": round(score, 1)} for score, key, message in hints],
            "baseline_ready": self.calibrated,
            "baseline_count": min(len(self._curves), self.baseline_reps),
            "baseline_reps": self.baseline_reps,
        }


def joint_phrase(names) -> str:
    """Merge left/right labels of the same joint (e.g. left + right elbow -> elbow); other joints are listed."""

    labels = [ANGLE_LABELS[n] for n in names]
    bases = []
    for label in labels:
        base = label[1:] if label[:1] in "左右" else label
        if base not in bases:
            bases.append(base)
    return "、".join(bases)


def _posture_issue(name: str, signed: float) -> tuple[str, str]:
    """Key and instruction for a joint whose angle curve moved away from the personal
    baseline (the rule compares with the user's own first repetitions, so the message
    asks to stay consistent rather than to keep the joint still)."""

    label = ANGLE_LABELS[name]
    if name.endswith("shoulder"):
        change = "手臂抬得比前幾下高" if signed > 0 else "手臂放得比前幾下低"
        return f"posture_{name}_{'open' if signed > 0 else 'bend'}", f"{label[0]}{change}，保持一致"
    change = "伸得比前幾下直" if signed > 0 else "彎得比前幾下多"
    return f"posture_{name}_{'open' if signed > 0 else 'bend'}", f"{label}{change}，保持一致"


def describe_component(key: str) -> str:
    """UI label for a ``range_*`` / ``posture_*`` component key."""

    if key == "range_coach":
        return "幅度（對教練）"
    kind, _, name = key.partition("_")
    label = ANGLE_LABELS.get(name, name)
    return f"{label}幅度穩定" if kind == "range" else f"{label}姿勢穩定"


__all__ = [
    "ANGLE_LABELS",
    "BASELINE_REPS",
    "CoachRangeProfile",
    "RepRuleChecker",
    "angle_curves",
    "describe_component",
    "exercise_roles",
    "joint_phrase",
    "posture_component",
    "range_component",
    "shortfall",
    "trunk_curves",
    "trunk_offsets",
]
