"""Face detection and 68-point facial landmark extraction pipeline."""

from __future__ import annotations

import logging
import time as _time
from dataclasses import dataclass

import cv2
import numpy as np

from drowsiness_detection.config import AppConfig
from drowsiness_detection.geometry import (
    LEFT_EYE_IDXS,
    RIGHT_EYE_IDXS,
    compute_ear,
    compute_mar,
    enhance_low_light,
    estimate_head_pose,
)
from drowsiness_detection.models import ensure_dlib_predictor, ensure_yunet_model

logger = logging.getLogger(__name__)


@dataclass
class FaceResult:
    """Structured per-frame face detection and geometry output."""

    detected: bool = False
    landmarks: np.ndarray | None = None
    bbox: tuple[int, int, int, int] | None = None
    confidence: float = 0.0
    left_ear: float = 0.0
    right_ear: float = 0.0
    avg_ear: float = 0.0
    mar: float = 0.0
    is_yawning: bool = False
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    head_roll: float = 0.0
    low_light_active: bool = False
    frame_timestamp: float = 0.0

    @property
    def yawning_ratio(self) -> float:
        """Backward-compatible alias for ``mar``."""
        return self.mar


class FaceDetector:
    """Hybrid YuNet face detector + dlib 68-point landmark predictor."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        try:
            import dlib
        except ImportError as exc:
            raise RuntimeError(
                "dlib is required for live FaceDetector inference. "
                "Install it with `pip install dlib`."
            ) from exc

        yunet_path = ensure_yunet_model(config.models_dir, auto_download=True)
        predictor_path = ensure_dlib_predictor(config.models_dir)

        self._dlib = dlib
        self._yunet = cv2.FaceDetectorYN.create(
            str(yunet_path),
            "",
            (320, 320),
            score_threshold=config.face_detection_confidence,
            nms_threshold=0.3,
            top_k=5000,
        )
        self._predictor = dlib.shape_predictor(str(predictor_path))
        self._fail_count = 0
        self._smoothed_landmarks: np.ndarray | None = None
        self._alpha = config.landmark_ema_alpha
        self._smoothed_pitch = 0.0
        self._smoothed_yaw = 0.0
        self._smoothed_roll = 0.0
        self._pose_alpha = 0.4

        logger.info(
            "FaceDetector ready (yunet=%s, predictor=%s, conf=%.2f, ema=%.2f)",
            yunet_path.name,
            predictor_path.name,
            config.face_detection_confidence,
            self._alpha,
        )

    def detect(self, frame: np.ndarray, timestamp: float = 0.0) -> FaceResult:
        """Detect the primary face, extract landmarks, EAR, MAR, and head pose."""
        if timestamp <= 0.0:
            timestamp = _time.perf_counter()

        result = FaceResult(frame_timestamp=timestamp)
        if frame is None or frame.size == 0 or self._yunet is None:
            return result

        proc_frame = frame
        if self.config.low_light_enhancement:
            proc_frame, enhanced = enhance_low_light(
                frame, luma_threshold=self.config.low_light_luma_threshold
            )
            result.low_light_active = enhanced

        h, w = proc_frame.shape[:2]
        small = cv2.resize(proc_frame, (320, 320))
        if float(small.mean()) < 4.0:
            return result

        try:
            self._yunet.setInputSize((320, 320))
            count, data = self._yunet.detect(small)
        except Exception as exc:
            logger.debug("YuNet detect error: %s", exc)
            return result

        if count == 0 or data is None or len(data) == 0:
            return result

        best = data[int(np.argmax(data[:, -1]))]
        sx, sy = w / 320.0, h / 320.0
        x1 = max(0, int(best[0] * sx))
        y1 = max(0, int(best[1] * sy))
        x2 = min(w, int((best[0] + best[2]) * sx))
        y2 = min(h, int((best[1] + best[3]) * sy))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return result

        gray = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY)
        mx, my = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
        padded_rect = self._dlib.rectangle(
            max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
        )
        tight_rect = self._dlib.rectangle(x1, y1, x2, y2)

        shape = None
        for rect in (padded_rect, tight_rect):
            try:
                shape = self._predictor(gray, rect)
                break
            except Exception:
                continue

        if shape is None:
            self._fail_count += 1
            if self._fail_count <= 3:
                logger.warning(
                    "dlib predictor failed on frame %dx%d face=(%d,%d,%d,%d)",
                    w,
                    h,
                    x1,
                    y1,
                    x2 - x1,
                    y2 - y1,
                )
            return result

        self._fail_count = 0
        raw_lm = np.array(
            [(shape.part(i).x, shape.part(i).y) for i in range(68)],
            dtype=np.float64,
        )
        if (
            raw_lm[:, 0].min() < -5
            or raw_lm[:, 1].min() < -5
            or raw_lm[:, 0].max() > w + 5
            or raw_lm[:, 1].max() > h + 5
        ):
            return result

        # Jump-guarded EMA smoothing reduces jitter without smearing fast turns
        if self._smoothed_landmarks is not None and self._smoothed_landmarks.shape == raw_lm.shape:
            prev_center = self._smoothed_landmarks.mean(axis=0)
            curr_center = raw_lm.mean(axis=0)
            bbox_scale = max(x2 - x1, y2 - y1)
            if float(np.linalg.norm(curr_center - prev_center)) < bbox_scale * 0.30:
                self._smoothed_landmarks = (
                    self._alpha * raw_lm + (1.0 - self._alpha) * self._smoothed_landmarks
                )
            else:
                self._smoothed_landmarks = raw_lm.copy()
        else:
            self._smoothed_landmarks = raw_lm.copy()

        lm = self._smoothed_landmarks
        left_ear = compute_ear(lm, LEFT_EYE_IDXS)
        right_ear = compute_ear(lm, RIGHT_EYE_IDXS)
        mar = compute_mar(lm)

        pitch, yaw, roll = estimate_head_pose(lm, proc_frame.shape)
        self._smoothed_pitch = (
            self._pose_alpha * pitch + (1.0 - self._pose_alpha) * self._smoothed_pitch
        )
        self._smoothed_yaw = (
            self._pose_alpha * yaw + (1.0 - self._pose_alpha) * self._smoothed_yaw
        )
        self._smoothed_roll = (
            self._pose_alpha * roll + (1.0 - self._pose_alpha) * self._smoothed_roll
        )

        result.detected = True
        result.landmarks = lm.copy()
        result.bbox = (x1, y1, x2 - x1, y2 - y1)
        result.confidence = float(best[-1])
        result.left_ear = left_ear
        result.right_ear = right_ear
        result.avg_ear = (left_ear + right_ear) / 2.0
        result.mar = mar
        result.is_yawning = mar > self.config.yawning_threshold
        result.head_pitch = self._smoothed_pitch
        result.head_yaw = self._smoothed_yaw
        result.head_roll = self._smoothed_roll
        return result

    def close(self) -> None:
        self._yunet = None
        self._smoothed_landmarks = None
