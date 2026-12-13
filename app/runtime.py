"""Shared runtime contracts for one-to-four participant fitness sessions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np

TRACK_MAX_MISSED_FRAMES = 45
TRACK_MATCH_DISTANCE_RATIO = 0.22
SCORE_EMA_ALPHA = 0.30
RECENT_GRADES = 5  # grades / issues of the last repetitions kept for the score window
RECURRING_MIN = 2  # an issue seen in this many of the last repetitions stays on screen
STUDENT_LABELS = "ABCD"
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
    (27, 31), (28, 32),
)


SourceType = Literal["camera", "video"]
# Scoring is per repetition (inference.rep_scoring + inference.rep_rules). The retired
# frame-synchronised window mode lives only in git history (before 2026-12-09).


def draw_pose_detections(
    frame: np.ndarray,
    detections: list[Any],
) -> np.ndarray:
    """Draw detected skeletons over a full-size frame without cropping it."""

    displayed = np.asarray(frame).copy()
    if displayed.ndim != 3 or displayed.shape[2] != 3:
        raise ValueError(f"Expected BGR frame shape (H, W, 3), got {displayed.shape}")
    height, width = displayed.shape[:2]
    for detection in detections:
        landmarks = tuple(getattr(detection, "landmarks", ()))
        if len(landmarks) < 33:
            continue
        points: list[tuple[int, int] | None] = []
        for landmark in landmarks[:33]:
            visibility = float(getattr(landmark, "visibility", 1.0) or 0.0)
            if visibility < 0.2:
                points.append(None)
                continue
            x = int(round(np.clip(float(landmark.x), 0.0, 1.0) * (width - 1)))
            y = int(round(np.clip(float(landmark.y), 0.0, 1.0) * (height - 1)))
            points.append((x, y))
        for start, end in POSE_CONNECTIONS:
            if points[start] is not None and points[end] is not None:
                cv2.line(displayed, points[start], points[end], (68, 214, 152), 3)
        for point in points:
            if point is not None:
                cv2.circle(displayed, point, 4, (255, 255, 255), -1)
                cv2.circle(displayed, point, 2, (79, 140, 255), -1)
    return displayed


@dataclass(frozen=True)
class RuntimeSettings:
    template_name: Optional[str] = None
    participant_count: int = 1
    source_type: SourceType = "camera"
    camera_index: int = 0
    video_path: Optional[Path] = None
    loop_video: bool = False
    music_path: Optional[Path] = None

    def __post_init__(self) -> None:
        if not 1 <= int(self.participant_count) <= 4:
            raise ValueError("participant_count must be between 1 and 4")
        if self.source_type not in ("camera", "video"):
            raise ValueError("source_type must be 'camera' or 'video'")
        if self.source_type == "video" and self.video_path is None:
            raise ValueError("video_path is required when source_type='video'")
        if int(self.camera_index) < 0:
            raise ValueError("camera_index must be non-negative")


def student_grid_shape(participant_count: int) -> tuple[int, int]:
    if not 1 <= int(participant_count) <= 4:
        raise ValueError("participant_count must be between 1 and 4")
    if participant_count == 1:
        return 1, 1
    if participant_count == 2:
        return 1, 2
    return 2, 2


@dataclass
class StudentState:
    label: str
    frames_seen: int = 0
    last_seen_frame: int = -1
    missed_frames: int = 0
    center: Optional[tuple[float, float]] = None
    bbox: Optional[tuple[int, int, int, int]] = None
    detection: Optional[Any] = None
    pairwise_score: Optional[float] = None
    structure_score: Optional[float] = None
    final_score: Optional[float] = None
    score_breakdown: dict[str, Any] = field(default_factory=dict)

    def append_detection(self, detection: Any, frame_index: int) -> None:
        self.frames_seen += 1
        self.last_seen_frame = int(frame_index)
        self.missed_frames = 0
        self.center = tuple(detection.center)
        self.bbox = tuple(detection.bbox)
        self.detection = detection

    def mark_missing(self) -> None:
        self.missed_frames += 1
        self.detection = None

    def update_scores(
        self,
        *,
        pairwise_score: float,
        structure_score: Optional[float],
        final_score: float,
        structure_components: dict[str, float],
    ) -> None:
        """Keep raw inference values while exposing stable EMA display scores."""

        def smooth(previous: Optional[float], current: Optional[float]) -> Optional[float]:
            if current is None:
                return None
            current = float(current)
            if previous is None:
                return current
            return float(
                SCORE_EMA_ALPHA * current
                + (1.0 - SCORE_EMA_ALPHA) * float(previous)
            )

        previous_components = self.score_breakdown.get("structure_components") or {}
        smoothed_components = {
            str(key): float(smooth(previous_components.get(str(key)), value))
            for key, value in structure_components.items()
        }
        self.pairwise_score = smooth(self.pairwise_score, pairwise_score)
        self.structure_score = smooth(self.structure_score, structure_score)
        self.final_score = smooth(self.final_score, final_score)
        self.score_breakdown.update(
            {
                "raw_pairwise_score": float(pairwise_score),
                "raw_structure_score": (
                    None if structure_score is None else float(structure_score)
                ),
                "raw_final_score": float(final_score),
                "raw_structure_components": {
                    str(key): float(value)
                    for key, value in structure_components.items()
                },
                "structure_components": smoothed_components,
            }
        )


@dataclass(frozen=True)
class RuntimeFrame:
    student_frame: np.ndarray
    teacher_frame: Optional[np.ndarray]
    students: tuple[StudentState, ...]
    frame_index: int
    detected_count: int
    ended: bool = False


def _next_label(states: dict[str, StudentState], participant_count: int) -> str | None:
    for label in STUDENT_LABELS[:participant_count]:
        if label not in states:
            return label
    return None


def update_tracks(
    states: dict[str, StudentState],
    detections: list[Any],
    frame_shape: tuple[int, ...],
    frame_index: int,
    participant_count: int,
) -> None:
    if not 1 <= participant_count <= 4:
        raise ValueError("participant_count must be between 1 and 4")
    for state in states.values():
        state.mark_missing()
    used: set[str] = set()
    threshold = max(frame_shape[:2]) * TRACK_MATCH_DISTANCE_RATIO
    for detection in detections[:participant_count]:
        label = None
        distance = float("inf")
        for candidate_label, state in states.items():
            if candidate_label in used or state.center is None:
                continue
            current = float(
                np.linalg.norm(np.asarray(detection.center) - np.asarray(state.center))
            )
            if current <= threshold and current < distance:
                label, distance = candidate_label, current
        if label is None:
            label = _next_label(states, participant_count)
            if label is None:
                continue
            states[label] = StudentState(label)
        states[label].append_detection(detection, frame_index)
        used.add(label)
    expired = [
        label
        for label, state in states.items()
        if state.missed_frames > TRACK_MAX_MISSED_FRAMES
    ]
    for label in expired:
        del states[label]


from inference.rep_rules import BASELINE_REPS  # noqa: E402


PHASE_LABELS = ("開始", "前段", "中段", "後段", "收尾")  # the 5 overlapping phase windows of one repetition


def build_advice(
    current: list[dict],
    history: list[list[dict]],
    baseline_ready: Optional[bool],
    *,
    grade: Optional[str] = None,
    hints: Optional[list[dict]] = None,
    phase_scores: Optional[list[float]] = None,
    baseline_progress: Optional[tuple[int, int]] = None,
) -> list[str]:
    """Advice lines for the score window.

    1. this repetition's rule issues, then issues that recur in the last repetitions;
    2. if none and the grade is not the top grade, something to work on anyway, so the
       advice never contradicts the grade: the rule check closest to its threshold, else
       the phase that differs most from the coach according to the model;
    3. "correct movement" only when the grade is the top grade (or unknown) and nothing
       was found.
    While the personal baseline is being built, its progress is always appended.
    """

    lines = [f"這一下：{issue['message']}" for issue in current[:2]]
    shown = {issue["key"] for issue in current[:2]}
    counts: dict[str, list] = {}
    for rep_issues in history:
        for issue in rep_issues:
            entry = counts.setdefault(issue["key"], [0, issue["message"]])
            entry[0] += 1
    recurring = sorted(((n, key, msg) for key, (n, msg) in counts.items() if n >= RECURRING_MIN and key not in shown),
                       key=lambda item: -item[0])
    for n, _key, message in recurring[: max(0, 3 - len(lines))]:
        lines.append(f"最近 {len(history)} 下有 {n} 下：{message}")
    if not lines and grade is not None and grade != "好":
        if hints:
            lines.append(f"可以再注意：{hints[0]['message']}")
        elif phase_scores:
            weakest = int(np.argmin(phase_scores))
            label = PHASE_LABELS[weakest] if len(phase_scores) == len(PHASE_LABELS) else f"第 {weakest + 1} 段"
            lines.append(f"可以再注意：動作{label}和教練差最多，放慢對照教練")
    if not lines:
        lines.append("動作正確" if baseline_ready is not False or grade is not None else "")
    if baseline_ready is False:
        done, total = baseline_progress or (0, BASELINE_REPS)
        lines.append(f"個人基準建立中（{done}/{total}）")
    return [line for line in lines if line]


class FitnessRuntime:
    """Owns session state and resources; UI code only drives this public API."""

    def __init__(
        self,
        settings: RuntimeSettings,
        *,
        capture: Any = None,
        pose_estimator: Any = None,
        music_player: Any = None,
        scorer: Any = None,
        template_bundle: Optional[dict[str, Any]] = None,
    ) -> None:
        self.settings = settings
        self.capture = capture
        self.pose_estimator = pose_estimator
        self.music_player = music_player
        self.scorer = scorer
        self.template_bundle = template_bundle
        self.states: dict[str, StudentState] = {}
        self.paused = False
        self.closed = False
        self.frame_index = 0
        self.teacher_frame_index = 0
        self.fps = (
            float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
            if capture is not None and hasattr(capture, "get")
            else 30.0
        )
        self.teacher_capture: Any = None
        self.coach_reference: Any = None
        self.coach_fps = 30.0
        self.coach_rules: Any = None
        self.rep_trackers: dict[str, Any] = {}

    @classmethod
    def open(
        cls,
        settings: RuntimeSettings,
        *,
        checkpoint_path: str | Path,
        pose_model_path: str | Path | None,
        templates_dir: str | Path = "templates",
        device: str = "cpu",
        music_player: Any = None,
    ) -> "FitnessRuntime":
        from preprocessing.pose_estimation import PoseEstimator
        from inference.pairwise import PairwiseScorer
        from app.template_store import load_template_bundle

        if not settings.template_name:
            raise ValueError("template_name is required")
        if settings.source_type == "camera":
            capture = cv2.VideoCapture(settings.camera_index)
        else:
            capture = cv2.VideoCapture(str(Path(settings.video_path).resolve()))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError("Student camera/video source could not be opened")
        try:
            scorer = PairwiseScorer.load(checkpoint_path, device=device)
            bundle = load_template_bundle(
                settings.template_name,
                templates_dir=Path(templates_dir).resolve(),
            )
            # The coach skeletons are re-encoded with this checkpoint at start-up,
            # so the template's cached features need not match it.
            pose = PoseEstimator(
                pose_model_path,
                max_poses=settings.participant_count,
                allow_download=pose_model_path is None,
            )
            runtime = cls(
                settings,
                capture=capture,
                pose_estimator=pose,
                music_player=music_player,
                scorer=scorer,
                template_bundle=bundle,
            )
            teacher_video = bundle.get("teacher_video_path")
            if teacher_video:
                runtime.teacher_capture = cv2.VideoCapture(str(teacher_video))
                if not runtime.teacher_capture.isOpened():
                    runtime.teacher_capture.release()
                    runtime.teacher_capture = None
            runtime.enable_repetition_scoring()
            return runtime
        except Exception:
            capture.release()
            raise

    def _read_student(self) -> tuple[bool, Optional[np.ndarray]]:
        ok, frame = self.capture.read()
        if ok and frame is not None:
            return True, frame
        if self.settings.source_type == "video" and self.settings.loop_video:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return self.capture.read()
        return False, None

    def _read_teacher(self) -> Optional[np.ndarray]:
        if self.teacher_capture is None:
            return None
        ok, frame = self.teacher_capture.read()
        if ok and frame is not None:
            return frame
        self.teacher_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = self.teacher_capture.read()
        return frame if ok else None

    def enable_repetition_scoring(self) -> None:
        """Encode coach repetitions once; user repetitions are scored as they finish."""

        from inference.rep_scoring import CoachReference
        from app.template_store import fit3d_repetition_bounds

        if self.scorer is None or not self.template_bundle:
            raise RuntimeError("Repetition scoring needs a scorer and a template bundle")
        skeletons = self.template_bundle.get("teacher_skeletons")
        if skeletons is None:
            raise ValueError("Template has no teacher skeletons for repetition scoring")
        if self.teacher_capture is not None and hasattr(self.teacher_capture, "get"):
            self.coach_fps = float(self.teacher_capture.get(cv2.CAP_PROP_FPS) or 30.0)
        self.coach_reference = CoachReference.build(
            np.asarray(skeletons),
            self.scorer.encode_window,
            boundaries=fit3d_repetition_bounds(self.template_bundle.get("teacher_video_path")),
        )
        self.coach_rules = None
        try:
            from inference.rep_rules import CoachRangeProfile, exercise_roles

            roles = exercise_roles(self.template_bundle.get("exercise_type"))
            self.coach_rules = CoachRangeProfile.from_reps(self.coach_reference.repetitions, roles=roles)
        except ValueError:
            self.coach_rules = None  # model score only; no skeleton rules for this template
        self.rep_trackers.clear()

    def _score_repetition(self, state: StudentState) -> None:
        from inference.rep_scoring import RepScoreTracker

        tracker = self.rep_trackers.get(state.label)
        if tracker is None:
            rules = None
            if self.coach_rules is not None:
                from inference.rep_rules import RepRuleChecker

                rules = RepRuleChecker(self.coach_rules)
            tracker = RepScoreTracker(
                self.coach_reference,
                self.scorer.encode_window,
                self.scorer.score_embeddings,
                fps_ratio=self.fps / max(self.coach_fps, 1.0),
                rules=rules,
            )
            self.rep_trackers[state.label] = tracker
        result = tracker.push(state.detection.skeleton)
        if result is None:
            return
        rules = result.get("rules") or {}
        # The model score (similarity to the coach) stays the final score; the
        # skeleton rules explain what to fix and are shown as the structure score.
        state.update_scores(
            pairwise_score=result["score"],
            structure_score=rules.get("rule_score"),
            final_score=result["score"],
            structure_components=rules.get("components") or {},
        )
        from inference.score_display import display_score, grade

        template = (self.template_bundle or {}).get("template_name")
        shown = display_score(result["score"], template)
        recent = (list(state.score_breakdown.get("recent_grades") or []) + [grade(shown)])[-RECENT_GRADES:]
        issues = [dict(i) for i in (rules.get("issues") or [])]
        history = (list(state.score_breakdown.get("issue_history") or []) + [issues])[-RECENT_GRADES:]
        state.score_breakdown.update(
            {
                "rep_display_score": shown,
                "rep_grade": grade(shown),
                "recent_grades": recent,
                "issue_history": history,
                "advice": build_advice(
                    issues,
                    history,
                    rules.get("baseline_ready"),
                    grade=grade(shown),
                    hints=list(rules.get("hints") or []),
                    phase_scores=list(result.get("phase_scores") or []),
                    baseline_progress=(int(rules.get("baseline_count", 0)), int(rules.get("baseline_reps", BASELINE_REPS)))
                    if rules else None,
                ),
                "structure_score": state.structure_score,
                "feedback": list(rules.get("feedback") or []),
                "baseline_ready": rules.get("baseline_ready"),
                "rep_index": result["rep_index"],
                "rep_score": result["score"],
                "rep_phase_scores": result["phase_scores"],
                "pairwise_score": state.pairwise_score,
                "final_score": state.final_score,
            }
        )

    def tick(self) -> RuntimeFrame | None:
        if self.closed or self.paused:
            return None
        ok, student_frame = self._read_student()
        if not ok or student_frame is None:
            return RuntimeFrame(
                np.zeros((1, 1, 3), dtype=np.uint8),
                None,
                tuple(self.states[label] for label in sorted(self.states)),
                self.frame_index,
                0,
                ended=True,
            )
        timestamp_ms = int(round(self.frame_index * 1000.0 / max(self.fps, 1.0)))
        detections = self.pose_estimator.detect(student_frame, timestamp_ms)
        update_tracks(
            self.states,
            detections,
            student_frame.shape,
            self.frame_index,
            self.settings.participant_count,
        )
        if self.coach_reference is not None:
            # Segmentation needs every frame; scoring happens only when a repetition ends.
            for state in self.states.values():
                if state.last_seen_frame == self.frame_index and state.detection is not None:
                    self._score_repetition(state)
        teacher_frame = self._read_teacher()
        result = RuntimeFrame(
            student_frame=draw_pose_detections(student_frame, detections),
            teacher_frame=teacher_frame,
            students=tuple(self.states[label] for label in sorted(self.states)),
            frame_index=self.frame_index,
            detected_count=len(detections),
        )
        self.frame_index += 1
        self.teacher_frame_index += 1
        return result

    def pause(self) -> None:
        self.paused = True
        if self.music_player is not None and hasattr(self.music_player, "pause"):
            self.music_player.pause()

    def resume(self) -> None:
        self.paused = False
        if self.music_player is not None and hasattr(self.music_player, "resume"):
            self.music_player.resume()

    def toggle_pause(self) -> None:
        self.resume() if self.paused else self.pause()

    def reset(self) -> None:
        self.states.clear()
        self.rep_trackers.clear()
        self.frame_index = 0
        self.teacher_frame_index = 0
        if self.capture is not None and self.settings.source_type == "video":
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if self.teacher_capture is not None:
            self.teacher_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if self.music_player is not None and hasattr(self.music_player, "restart"):
            self.music_player.restart()

    def close(self) -> None:
        if self.closed:
            return
        if self.capture is not None and hasattr(self.capture, "release"):
            self.capture.release()
        if self.teacher_capture is not None and hasattr(self.teacher_capture, "release"):
            self.teacher_capture.release()
        if self.pose_estimator is not None and hasattr(self.pose_estimator, "close"):
            self.pose_estimator.close()
        if self.music_player is not None and hasattr(self.music_player, "close"):
            self.music_player.close()
        self.closed = True
