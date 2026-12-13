"""MediaPipe Tasks PoseLandmarker adapter shared by every runtime mode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional
from project_paths import REPO_ROOT
import urllib.request

import cv2
import numpy as np

from preprocessing.skeleton_conversion import (mediapipe_landmarks_to_array, mediapipe_landmarks_to_ntu)


RUNTIME_MEDIAPIPE_VERSION = "0.10.35"
MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
}


@dataclass(frozen=True)
class PoseDetection:
    landmarks: tuple[Any, ...]
    skeleton: np.ndarray
    mediapipe_pose: np.ndarray
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]


def resolve_pose_model(
    model_path: str | Path | None = None,
    *,
    variant: str = "full",
    allow_download: bool = True,
) -> Path:
    if variant not in MODEL_URLS:
        raise ValueError(f"Unknown PoseLandmarker variant: {variant}")
    default = REPO_ROOT / "assets" / "pose" / f"pose_landmarker_{variant}.task"
    legacy = REPO_ROOT / "models" / f"pose_landmarker_{variant}.task"
    path = (
        Path(model_path).expanduser()
        if model_path
        else default
    ).resolve()
    if not path.is_file():
        if path == legacy.resolve() and default.is_file():
            path = default.resolve()
        elif model_path is None and legacy.is_file():
            path = legacy.resolve()
    if path.is_file():
        return path
    if not allow_download:
        raise FileNotFoundError(f"PoseLandmarker model not found: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URLS[variant], path)
    return path


def _make_detection(landmarks: Iterable[Any], frame_shape: tuple[int, ...]) -> PoseDetection | None:
    values = tuple(landmarks)
    if len(values) < 33:
        return None
    height, width = frame_shape[:2]
    visible = [
        landmark
        for landmark in values[:33]
        if float(getattr(landmark, "visibility", 1.0) or 0.0) >= 0.2
    ] or list(values[:33])
    xs = [int(round(np.clip(float(item.x), 0.0, 1.0) * max(1, width - 1))) for item in visible]
    ys = [int(round(np.clip(float(item.y), 0.0, 1.0) * max(1, height - 1))) for item in visible]
    margin = max(8, int(round(0.03 * max(width, height))))
    bbox = (
        max(0, min(xs) - margin),
        max(0, min(ys) - margin),
        min(width - 1, max(xs) + margin),
        min(height - 1, max(ys) + margin),
    )
    return PoseDetection(
        landmarks=values,
        skeleton=mediapipe_landmarks_to_ntu(values, aspect_ratio=width / max(1, height)).astype(np.float32),
        mediapipe_pose=mediapipe_landmarks_to_array(values).astype(np.float32),
        bbox=bbox,
        center=((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5),
    )


class _MediaPipeTasksBackend:
    def __init__(self, model_path: Path, max_poses: int) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if getattr(mp, "__version__", None) != RUNTIME_MEDIAPIPE_VERSION:
            raise RuntimeError(
                f"Runtime requires mediapipe=={RUNTIME_MEDIAPIPE_VERSION}; "
                f"found {getattr(mp, '__version__', 'unknown')}"
            )
        self._mp = mp
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max_poses,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[list[Any]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        return [list(values) for values in result.pose_landmarks]

    def close(self) -> None:
        self._landmarker.close()


class PoseEstimator:
    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        max_poses: int = 1,
        variant: str = "full",
        allow_download: bool = True,
        backend: Optional[Any] = None,
    ) -> None:
        if not 1 <= int(max_poses) <= 4:
            raise ValueError("max_poses must be between 1 and 4")
        self.max_poses = int(max_poses)
        self.model_path = None
        if backend is None:
            self.model_path = resolve_pose_model(
                model_path,
                variant=variant,
                allow_download=allow_download,
            )
            backend = _MediaPipeTasksBackend(self.model_path, self.max_poses)
        self._backend = backend
        self._last_timestamp_ms = -1
        self._closed = False

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[PoseDetection]:
        if self._closed:
            raise RuntimeError("PoseEstimator is closed")
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        detections: list[PoseDetection] = []
        for landmarks in self._backend.detect(frame_bgr, timestamp_ms)[: self.max_poses]:
            detection = _make_detection(landmarks, frame_bgr.shape)
            if detection is not None:
                detections.append(detection)
        return detections

    def close(self) -> None:
        if not self._closed:
            self._backend.close()
            self._closed = True

    def __enter__(self) -> "PoseEstimator":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
