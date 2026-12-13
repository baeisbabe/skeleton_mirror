"""Extract template arrays with the formal runtime Pose and Pairwise encoder."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch

from project_paths import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.pose_estimation import PoseEstimator, RUNTIME_MEDIAPIPE_VERSION, resolve_pose_model
from inference.pairwise import PairwiseScorer, sha256_file


WINDOW_SIZE = 64


def process_video(
    video_path: str,
    device: str = "cuda",
    show_progress: bool = True,
    pairwise_checkpoint: str | None = None,
    pose_model: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    video = Path(video_path).resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    if not pairwise_checkpoint:
        raise ValueError("pairwise_checkpoint is required")
    target_device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
    scorer = PairwiseScorer.load(pairwise_checkpoint, device=target_device)
    estimator = PoseEstimator(pose_model, max_poses=1, allow_download=pose_model is None)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        estimator.close()
        raise RuntimeError(f"Video could not be opened: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    window = np.zeros((3, WINDOW_SIZE, 25, 1), dtype=np.float32)
    features, skeletons, poses = [], [], []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            detections = estimator.detect(frame, int(round(frame_index * 1000.0 / fps)))
            if detections:
                skeleton = detections[0].skeleton
                pose = detections[0].mediapipe_pose
            else:
                skeleton = np.zeros((3, 25), dtype=np.float32)
                pose = np.zeros((33, 4), dtype=np.float32)
            window[:, :-1] = window[:, 1:]
            window[:, -1, :, 0] = skeleton
            features.append(scorer.encode_window(window))
            skeletons.append(skeleton.copy())
            poses.append(pose.copy())
            frame_index += 1
            if show_progress and frame_index % 50 == 0:
                print(f"Processed {frame_index}/{total}", end="\r")
    finally:
        capture.release()
        estimator.close()
    arrays = (
        np.asarray(features, dtype=np.float32),
        np.asarray(skeletons, dtype=np.float32),
        np.asarray(poses, dtype=np.float32),
    )
    if not arrays[0].size or not all(np.isfinite(value).all() for value in arrays):
        raise RuntimeError("Template extraction produced empty or non-finite arrays")
    if show_progress:
        print(f"\nCompleted {len(arrays[0])} frames: {arrays[0].shape}")
    return arrays


def save_extracted_data(
    output_path: str,
    feature_data: np.ndarray,
    skeleton_data: np.ndarray,
    mediapipe_data: np.ndarray,
) -> Tuple[str, str]:
    feature_path = Path(output_path)
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    skeleton_path = feature_path.with_name(feature_path.name.replace("features", "skeletons"))
    mediapipe_path = feature_path.with_name(feature_path.name.replace("features", "mediapipe"))
    np.save(feature_path, feature_data)
    np.save(skeleton_path, skeleton_data)
    np.save(mediapipe_path, mediapipe_data)
    return str(skeleton_path), str(mediapipe_path)


def extract_video(
    video_path: str,
    output_path: str,
    device: str = "cuda",
    pairwise_checkpoint: str | None = None,
    pose_model: str | None = None,
) -> dict[str, object]:
    model_path = resolve_pose_model(pose_model, allow_download=pose_model is None)
    arrays = process_video(
        video_path,
        device=device,
        show_progress=True,
        pairwise_checkpoint=pairwise_checkpoint,
        pose_model=str(model_path),
    )
    save_extracted_data(output_path, *arrays)
    return {
        "mediapipe_version": RUNTIME_MEDIAPIPE_VERSION,
        "mediapipe_api": "tasks_pose_landmarker",
        "pose_model_sha256": sha256_file(model_path),
        "pairwise_checkpoint_sha256": sha256_file(pairwise_checkpoint),
        "feature_dim": int(arrays[0].shape[1]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract formal Pairwise template arrays.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pairwise-checkpoint", required=True)
    parser.add_argument("--pose-model", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract_video(
        args.video,
        args.output,
        device=args.device,
        pairwise_checkpoint=args.pairwise_checkpoint,
        pose_model=args.pose_model,
    )
