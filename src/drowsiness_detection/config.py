"""Validated configuration management for the Drowsiness Detection System."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class AppConfig:
    """Application configuration with JSON persistence and bounds validation."""

    # Camera / video source
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30

    # Detection & low-light enhancement
    face_detection_confidence: float = 0.6
    landmark_ema_alpha: float = 0.4
    low_light_enhancement: bool = True
    low_light_luma_threshold: float = 65.0
    models_dir: str = "assets/models"

    # EAR & adaptive calibration
    ear_threshold: float = 0.21
    ear_warmup_frames: int = 15
    ear_calibration_frames: int = 60
    ear_smoothing_alpha: float = 0.5
    ear_min_valid: float = 0.05
    ear_max_valid: float = 0.60
    sensitivity: float = 0.5

    # Blink detection
    blink_min_duration_ms: float = 60.0
    blink_max_duration_ms: float = 500.0
    blink_consecutive_frames: int = 2
    blink_rate_window_sec: float = 60.0

    # PERCLOS (Percentage of Eyelid Closure, P80)
    perclos_window_sec: float = 60.0
    perclos_warning_threshold: float = 0.15
    perclos_alarm_threshold: float = 0.25

    # Yawn detection (Mouth Aspect Ratio)
    yawning_threshold: float = 0.65
    yawn_min_duration_sec: float = 1.2
    yawn_cooldown_sec: float = 4.0
    yawn_window_sec: float = 300.0

    # Head pose compensation & nod / microsleep detection
    head_pose_adjustment: bool = True
    head_pitch_threshold: float = 15.0
    head_yaw_threshold: float = 20.0
    head_nod_pitch_deg: float = 22.0
    head_nod_duration_sec: float = 1.5

    # Drowsiness duration thresholds (seconds of continuous eye closure)
    drowsiness_warning_sec: float = 0.8
    drowsiness_alarm_sec: float = 1.5
    drowsiness_emergency_sec: float = 2.5

    # Audio, UI, logging
    alarm_volume: float = 0.7
    sounds_dir: str = "assets/sounds"
    graph_history_length: int = 120
    log_level: str = "INFO"
    log_dir: str = "logs"
    skip_frames: int = 0
    show_landmarks: bool = True
    show_ear_graph: bool = True
    show_cpu_usage: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Clamp numeric fields to safe, physically meaningful ranges."""
        self.camera_index = max(0, int(self.camera_index))
        self.frame_width = max(160, int(self.frame_width))
        self.frame_height = max(120, int(self.frame_height))
        self.target_fps = max(1, min(120, int(self.target_fps)))

        self.face_detection_confidence = _clamp(float(self.face_detection_confidence), 0.1, 0.99)
        self.landmark_ema_alpha = _clamp(float(self.landmark_ema_alpha), 0.05, 1.0)
        self.low_light_luma_threshold = _clamp(float(self.low_light_luma_threshold), 10.0, 180.0)

        self.ear_min_valid = _clamp(float(self.ear_min_valid), 0.01, 0.25)
        self.ear_max_valid = _clamp(float(self.ear_max_valid), self.ear_min_valid + 0.1, 1.0)
        self.ear_threshold = _clamp(float(self.ear_threshold), self.ear_min_valid, self.ear_max_valid)
        self.ear_warmup_frames = max(0, int(self.ear_warmup_frames))
        self.ear_calibration_frames = max(5, int(self.ear_calibration_frames))
        self.ear_smoothing_alpha = _clamp(float(self.ear_smoothing_alpha), 0.05, 1.0)
        self.sensitivity = _clamp(float(self.sensitivity), 0.0, 1.0)

        self.blink_min_duration_ms = _clamp(float(self.blink_min_duration_ms), 10.0, 300.0)
        self.blink_max_duration_ms = _clamp(
            float(self.blink_max_duration_ms), self.blink_min_duration_ms + 50.0, 1500.0
        )
        self.blink_consecutive_frames = max(1, int(self.blink_consecutive_frames))
        self.blink_rate_window_sec = _clamp(float(self.blink_rate_window_sec), 5.0, 600.0)

        self.perclos_window_sec = _clamp(float(self.perclos_window_sec), 5.0, 600.0)
        self.perclos_warning_threshold = _clamp(float(self.perclos_warning_threshold), 0.05, 0.80)
        self.perclos_alarm_threshold = _clamp(
            float(self.perclos_alarm_threshold),
            self.perclos_warning_threshold + 0.02,
            0.95,
        )

        self.yawning_threshold = _clamp(float(self.yawning_threshold), 0.25, 1.50)
        self.yawn_min_duration_sec = _clamp(float(self.yawn_min_duration_sec), 0.3, 10.0)
        self.yawn_cooldown_sec = _clamp(float(self.yawn_cooldown_sec), 0.5, 60.0)
        self.yawn_window_sec = _clamp(float(self.yawn_window_sec), 30.0, 3600.0)

        self.head_pitch_threshold = _clamp(float(self.head_pitch_threshold), 5.0, 60.0)
        self.head_yaw_threshold = _clamp(float(self.head_yaw_threshold), 5.0, 75.0)
        self.head_nod_pitch_deg = _clamp(float(self.head_nod_pitch_deg), 10.0, 75.0)
        self.head_nod_duration_sec = _clamp(float(self.head_nod_duration_sec), 0.3, 10.0)

        self.drowsiness_warning_sec = _clamp(float(self.drowsiness_warning_sec), 0.1, 10.0)
        self.drowsiness_alarm_sec = max(
            self.drowsiness_warning_sec + 0.1, float(self.drowsiness_alarm_sec)
        )
        self.drowsiness_emergency_sec = max(
            self.drowsiness_alarm_sec + 0.1, float(self.drowsiness_emergency_sec)
        )

        self.alarm_volume = _clamp(float(self.alarm_volume), 0.0, 1.0)
        self.graph_history_length = max(20, min(1000, int(self.graph_history_length)))
        self.skip_frames = max(0, int(self.skip_frames))
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        lvl = str(self.log_level).upper()
        self.log_level = lvl if lvl in valid_levels else "INFO"

    @classmethod
    def _coerce(cls, current: Any, value: Any) -> Any:
        if isinstance(current, bool):
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        if isinstance(current, int):
            return int(value)
        if isinstance(current, float):
            return float(value)
        if isinstance(current, str):
            return str(value)
        return value

    @classmethod
    def load(cls, path: str | Path = "settings.json") -> AppConfig:
        """Load configuration from JSON, falling back to safe defaults on error."""
        cfg_path = Path(path)
        config = cls()
        if not cfg_path.exists():
            logger.info("Config file %s not found; using defaults", cfg_path)
            return config

        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read config %s (%s); using defaults", cfg_path, exc)
            return config

        if not isinstance(raw, dict):
            logger.warning("Config %s must be a JSON object; using defaults", cfg_path)
            return config

        known_fields = {f.name for f in fields(cls)}
        for key, value in raw.items():
            if key not in known_fields:
                continue
            try:
                setattr(config, key, cls._coerce(getattr(config, key), value))
            except (TypeError, ValueError) as exc:
                logger.warning("Ignoring invalid config value %s=%r (%s)", key, value, exc)

        config.validate()
        logger.info("Config loaded from %s", cfg_path)
        return config

    def save(self, path: str | Path = "settings.json") -> None:
        """Save configuration as formatted JSON."""
        cfg_path = Path(path)
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        self.validate()
        cfg_path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
