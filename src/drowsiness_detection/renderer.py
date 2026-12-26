"""Frame visualization and HUD overlay rendering."""

from __future__ import annotations

import cv2
import numpy as np

from drowsiness_detection.detectors import FaceResult
from drowsiness_detection.fatigue_engine import DrowsinessLevel, FatigueMetrics
from drowsiness_detection.geometry import INNER_MOUTH_IDXS, LEFT_EYE_IDXS, RIGHT_EYE_IDXS

# BGR colors for OpenCV drawing
_LEVEL_BGR = {
    DrowsinessLevel.NORMAL: (70, 200, 90),
    DrowsinessLevel.WARNING: (0, 200, 255),
    DrowsinessLevel.ALARM: (0, 140, 255),
    DrowsinessLevel.EMERGENCY: (40, 40, 255),
}


def draw_face_landmarks(
    frame: np.ndarray,
    face: FaceResult,
    show_bbox: bool = True,
) -> np.ndarray:
    """Draw face bounding box, 68 landmarks, eye contours, and inner mouth contour."""
    if not face.detected or face.landmarks is None:
        return frame

    vis = frame
    lm = face.landmarks
    if show_bbox and face.bbox is not None:
        x, y, bw, bh = face.bbox
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (70, 200, 90), 2)

    for i in range(min(68, len(lm))):
        cv2.circle(vis, (int(lm[i, 0]), int(lm[i, 1])), 1, (190, 190, 190), -1)

    for idxs, color in (
        (LEFT_EYE_IDXS, (0, 230, 255)),
        (RIGHT_EYE_IDXS, (255, 230, 0)),
        (INNER_MOUTH_IDXS, (255, 140, 200)),
    ):
        pts = [(int(lm[i, 0]), int(lm[i, 1])) for i in idxs]
        for j in range(len(pts)):
            cv2.line(vis, pts[j], pts[(j + 1) % len(pts)], color, 1, cv2.LINE_AA)
            cv2.circle(vis, pts[j], 2, color, -1)

    return vis


def draw_hud(
    frame: np.ndarray,
    face: FaceResult,
    metrics: FatigueMetrics,
    fps: float = 0.0,
    show_landmarks: bool = True,
) -> np.ndarray:
    """Render telemetry HUD, calibration progress, PERCLOS bar, and alert banner."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    if show_landmarks and face.detected:
        draw_face_landmarks(vis, face)

    level_color = _LEVEL_BGR.get(metrics.drowsiness_level, (180, 180, 180))

    # Top translucent status strip
    strip = vis.copy()
    cv2.rectangle(strip, (0, 0), (w, 34), (18, 18, 24), -1)
    cv2.addWeighted(strip, 0.72, vis, 0.28, 0, vis)

    cv2.putText(
        vis,
        f"FPS: {fps:.0f}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"EAR: {metrics.smoothed_ear:.3f} (thr {metrics.threshold:.3f})",
        (95, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        level_color if face.detected else (160, 160, 160),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"MAR: {metrics.mar:.2f}",
        (330, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 160, 210) if metrics.is_yawning else (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        metrics.drowsiness_level.name,
        (w - 135, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        level_color,
        2,
        cv2.LINE_AA,
    )

    if metrics.low_light_active:
        cv2.putText(
            vis,
            "LOW-LIGHT CLAHE",
            (10, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )

    # Calibration progress bar
    if not metrics.calibration_done:
        bar_w = min(280, w - 40)
        bx, by = (w - bar_w) // 2, h - 42
        cv2.rectangle(vis, (bx, by), (bx + bar_w, by + 16), (35, 35, 45), -1)
        fill_w = int(bar_w * max(0.0, min(1.0, metrics.calibration_progress)))
        cv2.rectangle(vis, (bx, by), (bx + fill_w, by + 16), (0, 200, 255), -1)
        cv2.putText(
            vis,
            f"Calibrating {metrics.calibration_progress * 100:.0f}%",
            (bx + 8, by - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )
    else:
        # Bottom PERCLOS bar + blink/yawn counters
        bar_w = 140
        bx, by = 10, h - 22
        cv2.rectangle(vis, (bx, by), (bx + bar_w, by + 10), (45, 45, 55), -1)
        p_fill = int(bar_w * max(0.0, min(1.0, metrics.perclos * 2.0)))
        p_color = (40, 40, 255) if metrics.perclos >= 0.25 else (0, 200, 255) if metrics.perclos >= 0.15 else (70, 200, 90)
        cv2.rectangle(vis, (bx, by), (bx + p_fill, by + 10), p_color, -1)
        cv2.putText(
            vis,
            f"PERCLOS {metrics.perclos * 100:.0f}%",
            (bx, by - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"Blinks: {metrics.blink_count}  Yawns: {metrics.yawn_count}",
            (170, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )
        if metrics.eyes_closed_duration_sec > 0.05:
            cv2.putText(
                vis,
                f"Closed: {metrics.eyes_closed_duration_sec:.1f}s",
                (w - 150, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                level_color,
                2,
                cv2.LINE_AA,
            )

    # Alert border & banner
    if metrics.drowsiness_level == DrowsinessLevel.EMERGENCY:
        cv2.rectangle(vis, (0, 0), (w - 1, h - 1), (30, 30, 255), 8)
        cv2.putText(
            vis,
            "WAKE UP!",
            (max(20, w // 2 - 125), h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (30, 30, 255),
            4,
            cv2.LINE_AA,
        )
    elif metrics.drowsiness_level == DrowsinessLevel.ALARM:
        cv2.rectangle(vis, (0, 0), (w - 1, h - 1), (0, 140, 255), 5)
    elif metrics.drowsiness_level == DrowsinessLevel.WARNING:
        cv2.rectangle(vis, (0, 0), (w - 1, h - 1), (0, 200, 255), 3)

    return vis
