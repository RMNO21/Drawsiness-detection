"""Comprehensive tests for FatigueEngine multi-modal detection and bug regressions."""

from __future__ import annotations

import pytest

from drowsiness_detection.config import AppConfig
from drowsiness_detection.detectors import FaceResult
from drowsiness_detection.fatigue_engine import (
    DrowsinessLevel,
    EyeState,
    FatigueEngine,
)


def _calibrate(
    engine: FatigueEngine,
    open_ear: float = 0.30,
    fps: float = 30.0,
    inject_blinks: bool = False,
) -> float:
    dt = 1.0 / fps
    ts = 10.0
    n = engine.config.ear_warmup_frames + engine.config.ear_calibration_frames
    for i in range(n):
        ear = 0.09 if (inject_blinks and i in (25, 26, 40, 41)) else open_ear
        engine.process(
            FaceResult(detected=True, avg_ear=ear, left_ear=ear, right_ear=ear, confidence=0.95, frame_timestamp=ts),
            fps=fps,
        )
        ts += dt
    assert engine.is_calibrated
    return ts


def test_calibration_iqr_outlier_rejection_and_progress() -> None:
    cfg = AppConfig(ear_warmup_frames=5, ear_calibration_frames=40)
    engine = FatigueEngine(cfg)
    assert not engine.is_calibrated
    assert engine.calibration_progress == 0.0

    engine.process(FaceResult(detected=True, avg_ear=0.32, frame_timestamp=1.0))
    assert 0.0 < engine.calibration_progress < 1.0

    _calibrate(engine, open_ear=0.32, inject_blinks=True)
    assert engine.calibration_progress == 1.0
    assert engine.open_ear == pytest.approx(0.32, abs=0.01)


def test_sensitivity_direction_monotonic() -> None:
    """Regression test: higher sensitivity must produce a HIGHER EAR threshold."""
    cfg = AppConfig(ear_warmup_frames=0, ear_calibration_frames=20)
    engine = FatigueEngine(cfg)
    _calibrate(engine, open_ear=0.30)

    engine.set_sensitivity(0.0)
    low_thr = engine.threshold
    low_hyst = engine.hysteresis

    engine.set_sensitivity(0.5)
    mid_thr = engine.threshold

    engine.set_sensitivity(1.0)
    high_thr = engine.threshold
    high_hyst = engine.hysteresis

    assert low_thr < mid_thr < high_thr
    assert low_hyst > high_hyst


def test_glitch_rejected_and_normal_blink_counted() -> None:
    cfg = AppConfig(ear_warmup_frames=2, ear_calibration_frames=10, blink_consecutive_frames=2)
    engine = FatigueEngine(cfg)
    ts = _calibrate(engine, open_ear=0.30, fps=30.0)
    dt = 1.0 / 30.0

    # 1-frame glitch should NOT count as a blink
    engine.process(FaceResult(detected=True, avg_ear=0.10, frame_timestamp=ts))
    ts += dt
    m = engine.process(FaceResult(detected=True, avg_ear=0.30, frame_timestamp=ts))
    ts += dt
    assert m.blink_count == 0

    # Two valid blinks (5 frames = ~167ms each)
    for _ in range(2):
        for _ in range(5):
            engine.process(FaceResult(detected=True, avg_ear=0.10, frame_timestamp=ts))
            ts += dt
        m = engine.process(FaceResult(detected=True, avg_ear=0.30, frame_timestamp=ts))
        ts += dt
        assert m.eye_state == EyeState.BLINKING
        for _ in range(20):
            m = engine.process(FaceResult(detected=True, avg_ear=0.30, frame_timestamp=ts))
            ts += dt

    assert m.blink_count == 2
    assert m.blink_rate > 0.0


def test_ear_velocity_and_left_right_propagation() -> None:
    cfg = AppConfig(ear_warmup_frames=2, ear_calibration_frames=10)
    engine = FatigueEngine(cfg)
    ts = _calibrate(engine, open_ear=0.30, fps=30.0)
    dt = 1.0 / 30.0

    closing = engine.process(
        FaceResult(detected=True, avg_ear=0.12, left_ear=0.11, right_ear=0.13, frame_timestamp=ts)
    )
    assert closing.ear_velocity < -0.5
    assert closing.left_ear == pytest.approx(0.11)
    assert closing.right_ear == pytest.approx(0.13)

    ts += dt
    opening = engine.process(
        FaceResult(detected=True, avg_ear=0.32, left_ear=0.31, right_ear=0.33, frame_timestamp=ts)
    )
    assert opening.ear_velocity > 0.5


def test_duration_escalation_levels() -> None:
    cfg = AppConfig(
        ear_warmup_frames=2,
        ear_calibration_frames=10,
        drowsiness_warning_sec=0.8,
        drowsiness_alarm_sec=1.5,
        drowsiness_emergency_sec=2.5,
    )
    engine = FatigueEngine(cfg)
    ts = _calibrate(engine, open_ear=0.30, fps=20.0)
    dt = 1.0 / 20.0

    seen_levels: set[DrowsinessLevel] = set()
    for _ in range(60):  # 3.0s closed
        m = engine.process(FaceResult(detected=True, avg_ear=0.10, frame_timestamp=ts))
        seen_levels.add(m.drowsiness_level)
        ts += dt

    assert DrowsinessLevel.WARNING in seen_levels
    assert DrowsinessLevel.ALARM in seen_levels
    assert DrowsinessLevel.EMERGENCY in seen_levels
    assert m.alert_reasons


def test_score_escalation_all_tiers_reachable() -> None:
    """Regression test: highest-first score check makes ALARM and EMERGENCY reachable."""
    cfg = AppConfig(
        ear_warmup_frames=0,
        ear_calibration_frames=10,
        drowsiness_warning_sec=10.0,
        drowsiness_alarm_sec=20.0,
        drowsiness_emergency_sec=30.0,
        perclos_warning_threshold=0.95,
        perclos_alarm_threshold=0.98,
    )
    engine = FatigueEngine(cfg)
    ts = _calibrate(engine, open_ear=0.30, fps=10.0)

    # Set score bands directly and step one open-eye frame
    engine._drowsiness_score = 40.0
    m_warn = engine.process(FaceResult(detected=True, avg_ear=0.30, frame_timestamp=ts))
    assert m_warn.drowsiness_level == DrowsinessLevel.WARNING

    engine._drowsiness_score = 68.0
    m_alarm = engine.process(FaceResult(detected=True, avg_ear=0.30, frame_timestamp=ts + 0.1))
    assert m_alarm.drowsiness_level == DrowsinessLevel.ALARM

    engine._drowsiness_score = 92.0
    m_emerg = engine.process(FaceResult(detected=True, avg_ear=0.30, frame_timestamp=ts + 0.2))
    assert m_emerg.drowsiness_level == DrowsinessLevel.EMERGENCY


def test_perclos_detection() -> None:
    cfg = AppConfig(
        ear_warmup_frames=0,
        ear_calibration_frames=10,
        perclos_window_sec=10.0,
        perclos_warning_threshold=0.15,
        perclos_alarm_threshold=0.25,
        drowsiness_warning_sec=5.0,
    )
    engine = FatigueEngine(cfg)
    ts = _calibrate(engine, open_ear=0.30, fps=10.0)
    dt = 0.1

    # 30% closed in 10s (30 closed, 70 open)
    for i in range(100):
        ear = 0.10 if (i % 10) < 3 else 0.30
        m = engine.process(FaceResult(detected=True, avg_ear=ear, frame_timestamp=ts))
        ts += dt

    assert m.perclos == pytest.approx(0.30, abs=0.04)
    assert m.drowsiness_level >= DrowsinessLevel.ALARM


def test_yawn_detection_and_cooldown() -> None:
    cfg = AppConfig(
        ear_warmup_frames=0,
        ear_calibration_frames=10,
        yawning_threshold=0.65,
        yawn_min_duration_sec=1.0,
        yawn_cooldown_sec=3.0,
    )
    engine = FatigueEngine(cfg)
    ts = _calibrate(engine, open_ear=0.30, fps=10.0)
    dt = 0.1

    # Hold mouth open for 2.0s -> 1 yawn (not multiple)
    for _ in range(20):
        m = engine.process(FaceResult(detected=True, avg_ear=0.30, mar=0.80, frame_timestamp=ts))
        ts += dt
    assert m.yawn_count == 1
    assert m.is_yawning is True

    # Close briefly, open immediately (within cooldown) -> still 1 yawn
    for _ in range(5):
        engine.process(FaceResult(detected=True, avg_ear=0.30, mar=0.20, frame_timestamp=ts))
        ts += dt
    for _ in range(15):
        m = engine.process(FaceResult(detected=True, avg_ear=0.30, mar=0.80, frame_timestamp=ts))
        ts += dt
    assert m.yawn_count == 1

    # Wait past cooldown, yawn again -> 2 yawns
    for _ in range(35):
        engine.process(FaceResult(detected=True, avg_ear=0.30, mar=0.20, frame_timestamp=ts))
        ts += dt
    for _ in range(15):
        m = engine.process(FaceResult(detected=True, avg_ear=0.30, mar=0.80, frame_timestamp=ts))
        ts += dt
    assert m.yawn_count == 2


def test_head_nod_and_face_lost_and_recalibrate() -> None:
    cfg = AppConfig(
        ear_warmup_frames=0,
        ear_calibration_frames=10,
        head_nod_pitch_deg=22.0,
        head_nod_duration_sec=1.2,
    )
    engine = FatigueEngine(cfg)
    ts = _calibrate(engine, open_ear=0.30, fps=10.0)
    dt = 0.1

    for _ in range(18):  # 1.8s downward pitch
        m = engine.process(FaceResult(detected=True, avg_ear=0.30, head_pitch=30.0, frame_timestamp=ts))
        ts += dt
    assert m.is_head_nodding is True
    assert m.drowsiness_level >= DrowsinessLevel.ALARM

    lost = engine.process(FaceResult(detected=False, frame_timestamp=ts))
    assert lost.eye_state == EyeState.UNKNOWN
    assert lost.state_machine_state == "UNKNOWN"

    engine.recalibrate()
    assert not engine.is_calibrated
