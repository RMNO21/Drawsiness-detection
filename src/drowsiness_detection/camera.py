"""Unified video source supporting live webcams and video files."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from drowsiness_detection.config import AppConfig

logger = logging.getLogger(__name__)


class VideoSource:
    """Context-managed wrapper over ``cv2.VideoCapture`` for webcams and files."""

    def __init__(
        self,
        config: AppConfig,
        source: int | str | Path | None = None,
        loop: bool = False,
    ) -> None:
        self.config = config
        self._source: int | str = (
            config.camera_index
            if source is None
            else (int(source) if isinstance(source, int) else str(source))
        )
        self._loop = loop
        self._cap: cv2.VideoCapture | None = None
        self._fps = 0.0
        self._source_fps = float(config.target_fps)
        self._fps_count = 0
        self._fps_timer = time.perf_counter()

    @property
    def is_file(self) -> bool:
        return isinstance(self._source, str)

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def current_fps(self) -> float:
        return self._fps

    @property
    def source_fps(self) -> float:
        return self._source_fps

    @property
    def frame_size(self) -> tuple[int, int]:
        if not self.is_open or self._cap is None:
            return (0, 0)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            logger.error("Failed to open video source: %s", self._source)
            return False

        if not self.is_file:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
            self._cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if 1.0 <= reported_fps <= 240.0:
            self._source_fps = reported_fps

        w, h = self.frame_size
        logger.info(
            "Opened video source %s (%dx%d @ %.1f FPS)",
            self._source,
            w,
            h,
            self._source_fps,
        )
        return True

    def read(self) -> np.ndarray | None:
        if not self.is_open or self._cap is None:
            return None
        ret, frame = self._cap.read()
        if (not ret or frame is None) and self.is_file and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()
        if not ret or frame is None:
            return None

        self._fps_count += 1
        now = time.perf_counter()
        elapsed = now - self._fps_timer
        if elapsed >= 1.0:
            self._fps = self._fps_count / elapsed
            self._fps_count = 0
            self._fps_timer = now
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoSource:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


# Backward-compatible alias
Camera = VideoSource
