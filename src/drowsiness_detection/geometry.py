"""Pure computer-vision geometry and low-light enhancement utilities."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

# dlib 68-point facial landmark indices
LEFT_EYE_IDXS: tuple[int, ...] = (36, 37, 38, 39, 40, 41)
RIGHT_EYE_IDXS: tuple[int, ...] = (42, 43, 44, 45, 46, 47)
INNER_MOUTH_IDXS: tuple[int, ...] = (60, 61, 62, 63, 64, 65, 66, 67)
OUTER_MOUTH_IDXS: tuple[int, ...] = tuple(range(48, 60))

# Canonical 3D generic face model points matching dlib indices [30, 8, 36, 45, 48, 54]
_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (30)
        (0.0, -63.6, -12.5),      # Chin (8)
        (-43.3, 32.7, -26.0),     # Left eye outer corner (36)
        (43.3, 32.7, -26.0),      # Right eye outer corner (45)
        (-28.9, -28.9, -24.1),    # Left mouth corner (48)
        (28.9, -28.9, -24.1),     # Right mouth corner (54)
    ],
    dtype=np.float64,
)
_POSE_LANDMARK_IDXS: tuple[int, ...] = (30, 8, 36, 45, 48, 54)


def compute_ear(landmarks: np.ndarray, indices: Sequence[int]) -> float:
    """Compute the 6-point Eye Aspect Ratio (Soukupová & Čech, 2016).

    EAR = (||p1 - p5|| + ||p2 - p4||) / (2 * ||p0 - p3||)
    """
    pts = np.asarray(landmarks[list(indices)], dtype=np.float64)
    v1 = float(np.linalg.norm(pts[1] - pts[5]))
    v2 = float(np.linalg.norm(pts[2] - pts[4]))
    h = float(np.linalg.norm(pts[0] - pts[3]))
    if h < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


def compute_mar(landmarks: np.ndarray) -> float:
    """Compute the inner Mouth Aspect Ratio (MAR) for yawn detection.

    Uses inner lip pairs (61, 67), (62, 66), (63, 65) normalized by mouth
    corner width (60, 64).
    """
    pts = np.asarray(landmarks, dtype=np.float64)
    v1 = float(np.linalg.norm(pts[61] - pts[67]))
    v2 = float(np.linalg.norm(pts[62] - pts[66]))
    v3 = float(np.linalg.norm(pts[63] - pts[65]))
    h = float(np.linalg.norm(pts[60] - pts[64]))
    if h < 1e-6:
        return 0.0
    return float((v1 + v2 + v3) / (3.0 * h))


def _normalize_angle_deg(angle: float) -> float:
    """Normalize an Euler angle from solvePnP/RQDecomp3x3 to [-90, 90]-friendly range.

    Handles the +/-180 deg flip artifact produced by OpenCV's camera coordinate
    convention when the face faces the camera directly.
    """
    if angle > 90.0:
        angle -= 180.0
    elif angle < -90.0:
        angle += 180.0
    return float(max(-90.0, min(90.0, angle)))


def estimate_head_pose(
    landmarks: np.ndarray,
    frame_shape: Sequence[int],
) -> tuple[float, float, float]:
    """Estimate head pose (pitch, yaw, roll) in degrees via cv2.solvePnP.

    Convention (normalized):
    - ``pitch``: positive = nodding down toward chest, negative = tilting up.
    - ``yaw``: positive/negative = turning head left/right.
    - ``roll``: positive/negative = tilting head side-to-side.
    """
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if w <= 0 or h <= 0:
        return 0.0, 0.0, 0.0

    image_points = np.asarray(landmarks[list(_POSE_LANDMARK_IDXS)], dtype=np.float64)
    if image_points.shape != (6, 2) or not np.all(np.isfinite(image_points)):
        return 0.0, 0.0, 0.0

    focal_length = float(w)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, w / 2.0],
            [0.0, focal_length, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _tvec = cv2.solvePnP(
        _MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success or not np.all(np.isfinite(rvec)):
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)

    # Convert to canonical centered angles in degrees
    pitch = _normalize_angle_deg(float(angles[0]))
    yaw = _normalize_angle_deg(float(angles[1]))
    roll = _normalize_angle_deg(float(angles[2]))

    if not (np.isfinite(pitch) and np.isfinite(yaw) and np.isfinite(roll)):
        return 0.0, 0.0, 0.0
    return pitch, yaw, roll


def enhance_low_light(
    frame: np.ndarray,
    luma_threshold: float = 65.0,
    clahe_clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> tuple[np.ndarray, bool]:
    """Adaptively enhance dark BGR frames using gamma correction + LAB CLAHE.

    Returns ``(output_frame, enhanced)`` where ``enhanced`` is ``True`` only
    when mean luminance fell below ``luma_threshold``.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return frame, False

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    mean_luma = float(np.mean(l_channel))

    if mean_luma >= luma_threshold:
        return frame, False

    # Adaptive gamma: darker frames receive stronger brightening (capped for noise control)
    safe_luma = max(mean_luma, 5.0)
    gamma = float(np.clip(np.log(110.0 / 255.0) / np.log(safe_luma / 255.0), 0.35, 0.85))
    lut = np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    l_gamma = cv2.LUT(l_channel, lut)

    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_gamma)

    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True
