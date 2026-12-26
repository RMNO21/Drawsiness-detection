"""Tests for SessionMetrics, AlarmManager, and stdlib statistics isolation."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from drowsiness_detection.alarm import AlarmManager
from drowsiness_detection.config import AppConfig
from drowsiness_detection.fatigue_engine import DrowsinessLevel
from drowsiness_detection.metrics import SessionMetrics


def test_stdlib_statistics_not_shadowed() -> None:
    assert statistics.mean([1, 2, 3]) == 2
    assert hasattr(statistics, "stdev")


def test_session_metrics_discrete_episodes_and_exports(tmp_path: Path) -> None:
    metrics = SessionMetrics()

    # 20 frames NORMAL
    for i in range(20):
        metrics.update_frame(True, 0, DrowsinessLevel.NORMAL, 0.0, 30.0, timestamp=float(i))

    # 15 consecutive frames WARNING -> counts as 1 episode, not 15!
    for i in range(20, 35):
        metrics.update_frame(True, 1, DrowsinessLevel.WARNING, 1.0, 30.0, perclos=0.18, timestamp=float(i))

    # 10 consecutive frames ALARM -> 1 episode
    for i in range(35, 45):
        metrics.update_frame(True, 1, DrowsinessLevel.ALARM, 1.8, 30.0, perclos=0.28, timestamp=float(i))

    # 5 consecutive frames EMERGENCY -> 1 episode
    for i in range(45, 50):
        metrics.update_frame(True, 1, DrowsinessLevel.EMERGENCY, 2.7, 30.0, perclos=0.35, timestamp=float(i))

    # Back to NORMAL
    metrics.update_frame(True, 2, DrowsinessLevel.NORMAL, 0.0, 30.0, yawn_count=1, timestamp=50.0)

    assert metrics.warnings == 1
    assert metrics.alarms == 1
    assert metrics.emergencies == 1
    assert metrics.blinks == 2
    assert metrics.yawns == 1
    assert metrics.peak_perclos == 0.35
    assert len(metrics.alert_events) == 3

    # Bounded FPS sample buffer
    for _ in range(150):
        metrics.update_frame(True, 2, DrowsinessLevel.NORMAL, 0.0, 29.0)
    assert len(metrics.fps_samples) == 60

    csv_path = metrics.export_csv(tmp_path / "summary.csv")
    json_path = metrics.export_json(tmp_path / "summary.json")
    assert csv_path.is_file()
    assert json_path.is_file()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["warnings"] == 1
    assert parsed["alarms"] == 1
    assert parsed["emergencies"] == 1


def test_alarm_manager_level_reset_and_mute() -> None:
    """Regression test: AlarmManager._level must reset when returning to NORMAL."""
    cfg = AppConfig(alarm_volume=0.8)
    mgr = AlarmManager(cfg)

    mgr.volume = 5.0
    assert mgr.volume == 1.0
    mgr.volume = -1.0
    assert mgr.volume == 0.0
    mgr.volume = 0.7

    mgr.update(DrowsinessLevel.ALARM)
    assert mgr.level == DrowsinessLevel.ALARM
    assert mgr.alarm_count == 1

    mgr.update(DrowsinessLevel.NORMAL)
    assert mgr.level == DrowsinessLevel.NORMAL

    # Re-entering WARNING must immediately escalate from NORMAL without interval blocking
    triggered = mgr.update(DrowsinessLevel.WARNING)
    assert triggered is True
    assert mgr.level == DrowsinessLevel.WARNING
    assert mgr.alarm_count == 2

    mgr.mute()
    assert mgr.is_muted is True
    assert mgr.update(DrowsinessLevel.EMERGENCY) is False
    mgr.unmute()
    assert mgr.is_muted is False
    mgr.close()
    assert mgr.level == DrowsinessLevel.NORMAL
