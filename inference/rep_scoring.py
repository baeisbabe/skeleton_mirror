"""Repetition-level coach-vs-user scoring for the fitness-mirror runtime (plan S6a).

The user does not have to stay frame-synchronised with the coach video. Instead:

1. Active angles come from the coach template (AIFit-style: joints that move most).
2. An online hysteresis segmenter cuts the user's skeleton stream into repetitions
   using the mean active angle, normalised between the coach's rest and peak values.
3. Each finished repetition is resampled to 128 frames and cut into the same five
   64-frame phase windows the model was trained on, then compared with the same
   phase of several coach repetitions; the scores are averaged (CoRe-style
   multi-exemplar averaging). ``RepScoreTracker`` keeps raw and EMA scores.
4. Optionally, the skeleton rules of ``inference/rep_rules.py`` check the same
   repetition (range vs the coach, posture vs the user's first repetitions).

Pure NumPy apart from the injected scorer, so it is testable without a camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from preprocessing.skeleton_perturbation import (
    DEFAULT_PHASE_STARTS,
    REPETITION_FRAMES,
    WINDOW_FRAMES,
    action_angle_roles,
    joint_angles,
)

ENTER_PROGRESS = 0.55  # progress (0 = rest, 1 = peak) that starts a repetition
EXIT_PROGRESS = 0.35   # progress the user must return below to finish it
MIN_REP_FRAMES = 12
MAX_REP_FRAMES = 600
SCORE_EMA_ALPHA = 0.30


def resample(sequence: np.ndarray, length: int = REPETITION_FRAMES) -> np.ndarray:
    values = np.asarray(sequence, dtype=np.float32)
    if len(values) < 2:
        raise ValueError("Resampling needs at least two frames")
    source = np.arange(len(values), dtype=np.float64)
    target = np.linspace(0.0, len(values) - 1.0, length)
    flat = values.reshape(len(values), -1)
    out = np.stack([np.interp(target, source, flat[:, c]) for c in range(flat.shape[1])], axis=1)
    return out.reshape((length,) + values.shape[1:]).astype(np.float32)


def repetition_windows(frames: np.ndarray) -> np.ndarray:
    """(T, 25, 3) repetition -> (5, 3, 64, 25, 1) phase windows, like the Fit3D builder."""

    rep = resample(frames, REPETITION_FRAMES)
    return np.stack(
        [rep[s:s + WINDOW_FRAMES].transpose(2, 0, 1)[..., None] for s in DEFAULT_PHASE_STARTS]
    ).astype(np.float32)


def active_angle_matrix(frames: np.ndarray, active: Sequence[str]) -> np.ndarray:
    angles = joint_angles(np.asarray(frames, dtype=np.float64))
    return np.stack([angles[name] for name in active], axis=1)  # (T, A)


@dataclass
class MotionProfile:
    """Coach-derived segmentation parameters.

    Active angles can move in opposite directions (e.g. the elbow closes while the
    shoulder opens), so the 1-D motion signal is the projection on the coach's first
    principal component of the active-angle trajectories, not their plain mean.
    ``typical_frames`` is the median coach repetition length; a user repetition must
    last at least ``MIN_DURATION_RATIO`` of it (after frame-rate scaling), which
    merges the double dips MediaPipe noise can create inside one repetition.
    """

    active: tuple[str, ...]
    mean: np.ndarray
    axis: np.ndarray
    rest: float
    peak: float
    typical_frames: float = 0.0

    @staticmethod
    def _signal_basis(frames: np.ndarray) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
        active, _passive = action_angle_roles([frames])
        if not active:
            raise ValueError("Coach template has no clearly moving joint; cannot segment repetitions")
        matrix = active_angle_matrix(frames, active)
        mean = matrix.mean(axis=0)
        _u, _s, vt = np.linalg.svd(matrix - mean, full_matrices=False)
        return tuple(active), mean, vt[0], (matrix - mean) @ vt[0]

    @classmethod
    def from_coach(
        cls, coach_frames: np.ndarray, boundaries: Sequence[int] | None = None
    ) -> "MotionProfile":
        """``boundaries``: optional annotated repetition borders (e.g. Fit3D ``rep_ann.json``)."""

        frames = np.asarray(coach_frames, dtype=np.float64)
        if boundaries is not None and len(boundaries) >= 2:
            b = [int(x) for x in boundaries if 0 <= int(x) < len(frames)]
            if len(b) < 2:
                raise ValueError("Coach repetition boundaries fall outside the template")
            active, mean, axis, signal = cls._signal_basis(frames[b[0]:b[-1]])
            signal = (active_angle_matrix(frames, active) - mean) @ axis
            rest = float(np.median(signal[b]))
            extremes = [signal[s:e][np.argmax(np.abs(signal[s:e] - rest))] for s, e in zip(b[:-1], b[1:])]
            peak = float(np.median(extremes))
            typical = float(np.median(np.diff(b)))
        else:
            active, mean, axis, signal = cls._signal_basis(frames)
            low, high = np.percentile(signal, 5), np.percentile(signal, 95)
            start = float(np.median(signal[: max(3, len(signal) // 20)]))
            rest, peak = (low, high) if abs(start - low) <= abs(start - high) else (high, low)
            typical = 0.0
        if abs(peak - rest) < 1e-3:
            raise ValueError("Coach motion range is too small to segment repetitions")
        return cls(active, mean, axis, float(rest), float(peak), typical)

    def progress(self, frames: np.ndarray) -> np.ndarray:
        signal = (active_angle_matrix(frames, self.active) - self.mean) @ self.axis
        return (signal - self.rest) / (self.peak - self.rest)


MIN_DURATION_RATIO = 0.25
SMOOTH_FRAMES = 9          # causal moving average of the motion signal
ADAPT_WINDOW_FRAMES = 300  # user range is re-estimated over this many recent frames
ADAPT_WARMUP_FRAMES = 30
ADAPT_MIN_RANGE = 0.3      # adapt only once the user moved >= 30% of the coach range


@dataclass
class RepSegmenter:
    """Online hysteresis segmentation; ``push`` returns a finished repetition or None.

    The motion direction comes from the coach, but rest/peak adapt to the user's own
    recent range (5th/95th percentiles), so a smaller or offset range of motion, a
    different body or camera angle still produces repetitions. ``fps_ratio`` = user
    fps / coach fps scales the coach-based durations. Validated against Fit3D
    rep annotations on the front camera.
    """

    profile: MotionProfile
    fps_ratio: float = 1.0
    enter: float = ENTER_PROGRESS
    exit: float = EXIT_PROGRESS
    max_frames: int = MAX_REP_FRAMES
    min_frames: int = field(init=False)
    _buffer: list = field(default_factory=list)
    _raw: list = field(default_factory=list)
    _smooth: list = field(default_factory=list)
    _active: bool = False

    def __post_init__(self) -> None:
        typical = self.profile.typical_frames * float(self.fps_ratio)
        self.min_frames = max(MIN_REP_FRAMES, int(round(MIN_DURATION_RATIO * typical)))
        self._window = max(ADAPT_WARMUP_FRAMES, int(round(ADAPT_WINDOW_FRAMES * float(self.fps_ratio))))

    def _progress(self, frame: np.ndarray) -> float:
        p = self.profile
        raw = float(((active_angle_matrix(frame[None], p.active) - p.mean) @ p.axis)[0])
        self._raw = (self._raw + [raw])[-SMOOTH_FRAMES:]
        value = float(np.mean(self._raw))
        self._smooth = (self._smooth + [value])[-self._window:]
        rest, peak = p.rest, p.peak
        if len(self._smooth) >= ADAPT_WARMUP_FRAMES:
            lo, hi = np.percentile(self._smooth, 5), np.percentile(self._smooth, 95)
            if hi - lo >= ADAPT_MIN_RANGE * abs(p.peak - p.rest):
                rest, peak = (lo, hi) if p.peak > p.rest else (hi, lo)
        return (value - rest) / (peak - rest)

    def push(self, skeleton: np.ndarray) -> Optional[np.ndarray]:
        frame = np.asarray(skeleton, dtype=np.float64)
        if frame.shape == (3, 25):
            frame = frame.T
        progress = self._progress(frame)
        if not self._active:
            # Idle: keep frames since the last rest frame so a repetition starts at rest.
            self._buffer = [frame] if progress <= self.exit else self._buffer[-self.max_frames:] + [frame]
            if progress >= self.enter:
                self._active = True
            return None
        self._buffer.append(frame)
        length = len(self._buffer)
        if progress <= self.exit and length >= self.min_frames:
            rep = np.stack(self._buffer)
            self._active, self._buffer = False, [frame]
            return rep if length <= self.max_frames else None
        if length > self.max_frames:
            self._active, self._buffer = False, [frame]
        return None


def segment(frames: np.ndarray, profile: MotionProfile, fps_ratio: float = 1.0) -> list[np.ndarray]:
    segmenter = RepSegmenter(profile, fps_ratio=fps_ratio)
    reps = []
    for frame in np.asarray(frames):
        rep = segmenter.push(frame)
        if rep is not None:
            reps.append(rep)
    return reps


@dataclass
class CoachReference:
    """Encoded phase windows of K coach repetitions: features shape (K, 5, D)."""

    profile: MotionProfile
    features: np.ndarray
    repetitions: list = field(default_factory=list)  # raw coach reps, for the skeleton rules

    @classmethod
    def build(
        cls,
        coach_frames: np.ndarray,
        encode: Callable[[np.ndarray], np.ndarray],
        max_reps: int = 5,
        boundaries: Sequence[int] | None = None,
    ) -> "CoachReference":
        """``coach_frames``: (T, 25, 3) or (T, 3, 25) teacher skeletons from the template.

        With annotated ``boundaries`` the coach repetitions are cut exactly there;
        otherwise they are found with the same online segmenter as the user's.
        """

        frames = np.asarray(coach_frames, dtype=np.float64)
        if frames.ndim == 3 and frames.shape[1] == 3:
            frames = frames.transpose(0, 2, 1)
        profile = MotionProfile.from_coach(frames, boundaries)
        if boundaries is not None and len(boundaries) >= 2:
            b = [int(x) for x in boundaries if 0 <= int(x) < len(frames)]
            reps = [frames[s:e] for s, e in zip(b[:-1], b[1:]) if e - s >= 2][:max_reps]
        else:
            reps = segment(frames, profile)[:max_reps]
        if not reps:
            raise ValueError("No complete repetition found in the coach template")
        features = np.stack([[encode(w) for w in repetition_windows(rep)] for rep in reps])
        return cls(profile, features.astype(np.float32), list(reps))


@dataclass
class RepScoreTracker:
    """Score finished repetitions against the coach; keep raw and EMA values (0-100)."""

    coach: CoachReference
    encode: Callable[[np.ndarray], np.ndarray]
    score_pair: Callable[[np.ndarray, np.ndarray], float]
    alpha: float = SCORE_EMA_ALPHA
    segmenter: RepSegmenter = field(init=False)
    rep_scores: list = field(default_factory=list)
    smoothed: Optional[float] = None

    fps_ratio: float = 1.0
    rules: Optional[object] = None  # inference.rep_rules.RepRuleChecker; adds result["rules"]

    def __post_init__(self) -> None:
        self.segmenter = RepSegmenter(self.coach.profile, fps_ratio=self.fps_ratio)

    def score_repetition(self, frames: np.ndarray) -> dict[str, object]:
        windows = repetition_windows(frames)
        phase_scores = []
        for phase, window in enumerate(windows):
            user = self.encode(window)
            phase_scores.append(float(np.mean([self.score_pair(ref[phase], user) for ref in self.coach.features])))
        score = float(np.mean(phase_scores))
        self.rep_scores.append(score)
        self.smoothed = score if self.smoothed is None else self.alpha * score + (1 - self.alpha) * self.smoothed
        result = {"rep_index": len(self.rep_scores), "score": score, "smoothed": self.smoothed,
                  "phase_scores": phase_scores, "frames": int(len(frames))}
        if self.rules is not None:
            result["rules"] = self.rules.check(frames)
        return result

    def push(self, skeleton: np.ndarray) -> Optional[dict[str, object]]:
        rep = self.segmenter.push(skeleton)
        return None if rep is None else self.score_repetition(rep)
