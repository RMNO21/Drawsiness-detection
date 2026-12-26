"""Driver Drowsiness Detection System v2.0.0."""

from __future__ import annotations

from drowsiness_detection.config import AppConfig
from drowsiness_detection.fatigue_engine import (
    AdaptiveEyeDetector,
    DrowsinessLevel,
    EyeState,
    FatigueEngine,
    FatigueMetrics,
)
from drowsiness_detection.metrics import SessionMetrics

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "AdaptiveEyeDetector",
    "AppConfig",
    "DrowsinessLevel",
    "EyeState",
    "FatigueEngine",
    "FatigueMetrics",
    "SessionMetrics",
]
