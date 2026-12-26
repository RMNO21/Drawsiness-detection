"""Unit tests for pure geometry and low-light enhancement functions."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from drowsiness_detection.geometry import (
    LEFT_EYE_IDXS,
    RIGHT_EYE_IDXS,
    compute_ear,
    compute_mar,
    enhance_low_light,
    estimate_head_pose,
)


def _make_landmarks(eye_open_px: float = 12.0, mouth_open_px: float = 4.0) -> np.ndarray:
    """Create a synthetic 68-point facial landmark array centered in 640x480."""
    lm = np.zeros((68, 2), dtype=np.float64)

    # Left eye (36..41): horizontal width = 40px
    lx, ly = 260.0, 200.0
    lm[36] = (lx - 20, ly)
    lm[37] = (lx - 7, ly - eye_open_px / 2)
    lm[38] = (lx + 7, ly - eye_open_px / 2)
    lm[39] = (lx + 20, ly)
    lm[40] = (lx + 7, ly + eye_open_px / 2)
    lm[41] = (lx - 7, ly + eye_open_px / 2)

    # Right eye (42..47): horizontal width = 40px
    rx, ry = 380.0, 200.0
    lm[42] = (rx - 20, ry)
    lm[43] = (rx - 7, ry - eye_open_px / 2)
    lm[44] = (rx + 7, ry - eye_open_px / 2)
    lm[45] = (rx + 20, ry)
    lm[46] = (rx + 7, ry + eye_open_px / 2)
    lm[47] = (rx - 7, ry + eye_open_px / 2)

    # Nose tip (30), Chin (8), Outer mouth corners (48, 54)
    lm[30] = (320.0, 250.0)
    lm[8] = (320.0, 355.0)
    lm[48] = (275.0, 305.0)
    lm[54] = (365.0, 305.0)

    # Inner mouth (60..67): width = 60px
    mx, my = 320.0, 305.0
    lm[60] = (mx - 30, my)
    lm[61] = (mx - 10, my - mouth_open_px / 2)
    lm[62] = (mx, my - mouth_open_px / 2)
    lm[63] = (mx + 10, my - mouth_open_px / 2)
    lm[64] = (mx + 30, my)
    lm[65] = (mx + 10, my + mouth_open_px / 2)
    lm[66] = (mx, my + mouth_open_px / 2)
    lm[67] = (mx - 10, my + mouth_open_px / 2)
    return lm


def test_compute_ear_open_vs_closed() -> None:
    open_lm = _make_landmarks(eye_open_px=12.0)
    closed_lm = _make_landmarks(eye_open_px=2.0)

    open_ear = compute_ear(open_lm, LEFT_EYE_IDXS)
    closed_ear = compute_ear(closed_lm, RIGHT_EYE_IDXS)

    assert open_ear == pytest.approx(12.0 / 40.0, abs=1e-6)
    assert closed_ear == pytest.approx(2.0 / 40.0, abs=1e-6)
    assert open_ear > closed_ear * 4.0


def test_compute_ear_degenerate_zero_width() -> None:
    lm = np.zeros((68, 2), dtype=np.float64)
    assert compute_ear(lm, LEFT_EYE_IDXS) == 0.0


def test_compute_mar_closed_vs_yawn() -> None:
    closed_lm = _make_landmarks(mouth_open_px=3.0)
    yawn_lm = _make_landmarks(mouth_open_px=48.0)

    mar_closed = compute_mar(closed_lm)
    mar_yawn = compute_mar(yawn_lm)

    assert mar_closed == pytest.approx(3.0 / 60.0, abs=1e-6)
    assert mar_yawn == pytest.approx(48.0 / 60.0, abs=1e-6)
    assert mar_yawn > 0.65 > mar_closed


def test_estimate_head_pose_finite_and_bounded() -> None:
    # Build ideal projected 2D points from a known frontal pose via cv2.projectPoints
    model_pts = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, -63.6, -12.5),
            (-43.3, 32.7, -26.0),
            (43.3, 32.7, -26.0),
            (-28.9, -28.9, -24.1),
            (28.9, -28.9, -24.1),
        ],
        dtype=np.float64,
    )
    w, h = 640, 480
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)
    proj, _ = cv2.projectPoints(
        model_pts,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 500.0]),
        cam,
        dist,
    )
    lm = np.zeros((68, 2), dtype=np.float64)
    for idx, pt in zip((30, 8, 36, 45, 48, 54), proj.reshape(-1, 2), strict=True):
        lm[idx] = pt

    pitch, yaw, roll = estimate_head_pose(lm, (h, w, 3))
    assert all(np.isfinite([pitch, yaw, roll]))
    assert abs(pitch) <= 90.0
    assert abs(yaw) <= 90.0
    assert abs(roll) <= 90.0


def test_estimate_head_pose_invalid_shape() -> None:
    lm = np.zeros((68, 2), dtype=np.float64)
    assert estimate_head_pose(lm, (0, 0, 3)) == (0.0, 0.0, 0.0)


def test_enhance_low_light_dark_vs_bright() -> None:
    dark = np.full((120, 160, 3), 22, dtype=np.uint8)
    dark[40:80, 50:110] = 45
    enhanced, was_enhanced = enhance_low_light(dark, luma_threshold=65.0)
    assert was_enhanced is True
    assert enhanced.shape == dark.shape
    assert float(enhanced.mean()) > float(dark.mean()) + 30.0

    bright = np.full((120, 160, 3), 160, dtype=np.uint8)
    out, was_enhanced_bright = enhance_low_light(bright, luma_threshold=65.0)
    assert was_enhanced_bright is False
    assert np.array_equal(out, bright)
