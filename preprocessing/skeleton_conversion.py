"""MediaPipe coordinates to the project NTU-compatible topology."""
from __future__ import annotations
import numpy as np

def mediapipe_landmarks_to_ntu(landmarks_like, aspect_ratio: float = 1.0) -> np.ndarray:
    """Convert 33 MediaPipe pose landmarks to NTU-compatible 25 joints.

    Accepts both legacy `NormalizedLandmarkList` objects and the landmark
    lists returned by MediaPipe Tasks PoseLandmarker.
    Output shape is `(3, 25)`, i.e. `(C, V)`.

    MediaPipe normalizes x by frame width and y by frame height (z uses roughly
    the x scale). ``aspect_ratio`` = width / height rescales x and z into
    frame-height units so non-square frames (e.g. 16:9 webcams) keep the same
    body geometry as the square 900x900 Fit3D training videos (ratio 1.0, unchanged).
    """
    aspect_ratio = float(aspect_ratio)
    if not np.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio}")
    if landmarks_like is None:
        return np.zeros((3, 25), dtype=np.float32)

    landmarks_seq = getattr(landmarks_like, "landmark", landmarks_like)
    if landmarks_seq is None or len(landmarks_seq) < 33:
        return np.zeros((3, 25), dtype=np.float32)

    landmarks = np.array(
        [[lm.x, lm.y, lm.z] for lm in landmarks_seq[:33]],
        dtype=np.float32,
    )
    if aspect_ratio != 1.0:
        landmarks[:, 0] *= aspect_ratio
        landmarks[:, 2] *= aspect_ratio
    ntu_joints = np.zeros((25, 3), dtype=np.float32)

    hip_center = (landmarks[23] + landmarks[24]) / 2.0
    shoulder_center = (landmarks[11] + landmarks[12]) / 2.0
    ntu_joints[0] = hip_center
    ntu_joints[1] = (shoulder_center + hip_center) / 2.0
    ntu_joints[20] = shoulder_center
    ntu_joints[2] = (landmarks[0] + shoulder_center) / 2.0
    ntu_joints[3] = landmarks[0]

    ntu_joints[4] = landmarks[11]
    ntu_joints[5] = landmarks[13]
    ntu_joints[6] = landmarks[15]
    ntu_joints[7] = landmarks[15]
    ntu_joints[21] = landmarks[19]
    ntu_joints[22] = landmarks[21]

    ntu_joints[8] = landmarks[12]
    ntu_joints[9] = landmarks[14]
    ntu_joints[10] = landmarks[16]
    ntu_joints[11] = landmarks[16]
    ntu_joints[23] = landmarks[20]
    ntu_joints[24] = landmarks[22]

    ntu_joints[12] = landmarks[23]
    ntu_joints[13] = landmarks[25]
    ntu_joints[14] = landmarks[27]
    ntu_joints[15] = landmarks[31]

    ntu_joints[16] = landmarks[24]
    ntu_joints[17] = landmarks[26]
    ntu_joints[18] = landmarks[28]
    ntu_joints[19] = landmarks[32]

    ntu_joints -= ntu_joints[0]
    return ntu_joints.transpose()


def mediapipe_landmarks_to_array(landmarks_like) -> np.ndarray:
    """Convert MediaPipe Pose landmarks to a stable ``(33, 4)`` array.

    Columns are ``x, y, z, visibility``. This representation is kept beside
    NTU-25 for explainable rules that need MediaPipe-only points such as heel
    landmarks 29 and 30. It is not used as CTR-GCN input.
    """
    if landmarks_like is None:
        return np.zeros((33, 4), dtype=np.float32)

    landmarks_seq = getattr(landmarks_like, "landmark", landmarks_like)
    if landmarks_seq is None or len(landmarks_seq) < 33:
        return np.zeros((33, 4), dtype=np.float32)

    return np.asarray(
        [
            [
                float(lm.x),
                float(lm.y),
                float(lm.z),
                float(getattr(lm, "visibility", 1.0)),
            ]
            for lm in landmarks_seq[:33]
        ],
        dtype=np.float32,
    )


def mediapipe_to_ntu(mp_results) -> np.ndarray:
    """Convert the 33 landmarks of legacy MediaPipe Pose results to NTU 25 joints.
    Output shape is `(3, 25)`, i.e. `(C, V)`.
    """
    if not mp_results or not mp_results.pose_landmarks:
        return np.zeros((3, 25), dtype=np.float32)
    return mediapipe_landmarks_to_ntu(mp_results.pose_landmarks)
