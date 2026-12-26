"""Multi-modal driver fatigue engine: EAR, PERCLOS, MAR yawns, and head nods."""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from drowsiness_detection.config import AppConfig
from drowsiness_detection.detectors import FaceResult

logger = logging.getLogger(__name__)


class EyeState(IntEnum):
    UNKNOWN = 0
    OPEN = 1
    CLOSING = 2
    CLOSED = 3
    OPENING = 4
    BLINKING = 5


class DrowsinessLevel(IntEnum):
    NORMAL = 0
    WARNING = 1
    ALARM = 2
    EMERGENCY = 3


@dataclass
class FatigueMetrics:
    """Comprehensive per-frame fatigue state and telemetry."""

    left_ear: float = 0.0
    right_ear: float = 0.0
    avg_ear: float = 0.0
    smoothed_ear: float = 0.0
    ear_velocity: float = 0.0
    mar: float = 0.0
    is_yawning: bool = False
    yawn_count: int = 0
    yawn_rate_per_5min: float = 0.0
    perclos: float = 0.0
    eye_state: EyeState = EyeState.UNKNOWN
    blink_count: int = 0
    blink_rate: float = 0.0
    eyes_closed_duration_sec: float = 0.0
    head_nod_duration_sec: float = 0.0
    is_head_nodding: bool = False
    drowsiness_level: DrowsinessLevel = DrowsinessLevel.NORMAL
    drowsiness_score: float = 0.0
    calibration_done: bool = False
    calibration_progress: float = 0.0
    threshold: float = 0.0
    state_machine_state: str = "UNKNOWN"
    confidence: float = 0.0
    consecutive_closed_frames: int = 0
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    head_roll: float = 0.0
    low_light_active: bool = False
    alert_reasons: list[str] = field(default_factory=list)


class FatigueEngine:
    """Real-time adaptive multi-modal fatigue detection engine.

    Combines:
    - IQR-outlier-rejected per-user EAR calibration with live progress.
    - Hysteresis eye-state machine with noise-resistant blink filtering.
    - Exact temporal EAR velocity (dEAR/dt).
    - Sliding-window PERCLOS (Percentage of Eyelid Closure, P80).
    - Sustained Mouth Aspect Ratio (MAR) yawn detection with refractory cooldown.
    - Head-pose EAR compensation & sustained head-nod microsleep detection.
    - Unified 0–100 fatigue score with strict highest-first alert escalation.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._init_state()

    def _init_state(self) -> None:
        # Calibration
        self._phase = "warmup" if self.config.ear_warmup_frames > 0 else "calibrating"
        self._warmup_frames = self.config.ear_warmup_frames
        self._calibration_target = self.config.ear_calibration_frames
        self._warmup_counter = 0
        self._calibration_vals: list[float] = []

        # Thresholds
        self._open_ear = 0.30
        self._threshold = self.config.ear_threshold
        self._hysteresis = 0.02
        self._sensitivity = self.config.sensitivity

        # Smoothing & velocity
        self._alpha = self.config.ear_smoothing_alpha
        self._smoothed_ear: float | None = None
        self._prev_smoothed_ear: float | None = None

        # Eye closure state
        self._eyes_are_closed = False
        self._closed_since: float | None = None
        self._closed_duration = 0.0
        self._closed_frames = 0

        # Blink tracking
        self._blink_count = 0
        self._blink_ts: deque[float] = deque(maxlen=500)

        # PERCLOS sliding window: (timestamp, is_closed)
        self._perclos_window: deque[tuple[float, bool]] = deque()

        # Yawn tracking
        self._yawn_since: float | None = None
        self._yawn_active = False
        self._yawn_last_counted_ts: float = -1e9
        self._yawn_count = 0
        self._yawn_ts: deque[float] = deque(maxlen=100)

        # Head nod tracking
        self._nod_since: float | None = None
        self._nod_duration = 0.0

        # Unified score
        self._drowsiness_score = 0.0

        # History for plotting
        self._ear_history: deque[float] = deque(maxlen=self.config.graph_history_length)
        self._thr_history: deque[float] = deque(maxlen=self.config.graph_history_length)

        self._last_ts: float | None = None
        self._apply_sensitivity()

    @property
    def ear_history(self) -> list[float]:
        return list(self._ear_history)

    @property
    def threshold_history(self) -> list[float]:
        return list(self._thr_history)

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def hysteresis(self) -> float:
        return self._hysteresis

    @property
    def open_ear(self) -> float:
        return self._open_ear

    @property
    def is_calibrated(self) -> bool:
        return self._phase == "adaptive"

    @property
    def sensitivity(self) -> float:
        return self._sensitivity

    @property
    def calibration_progress(self) -> float:
        if self._phase == "adaptive":
            return 1.0
        total = max(1, self._warmup_frames + self._calibration_target)
        done = self._warmup_counter + len(self._calibration_vals)
        return float(min(1.0, done / total))

    def set_sensitivity(self, value: float) -> None:
        """Set sensitivity in [0.0, 1.0].

        - 0.0 (Low / Conservative): lower EAR threshold (0.60x open EAR), larger hysteresis.
        - 0.5 (Balanced): moderate threshold (0.72x open EAR).
        - 1.0 (High / Aggressive): higher EAR threshold (0.84x open EAR), triggers earlier.
        """
        self._sensitivity = max(0.0, min(1.0, float(value)))
        self._apply_sensitivity()

    def _apply_sensitivity(self) -> None:
        if self._open_ear <= 0.0:
            return
        # Monotonically increasing threshold with sensitivity
        thr_factor = 0.60 + self._sensitivity * 0.24
        hyst_factor = 0.08 - self._sensitivity * 0.05
        self._threshold = self._open_ear * thr_factor
        self._hysteresis = self._open_ear * hyst_factor

    def recalibrate(self) -> None:
        """Restart warmup and baseline EAR calibration without discarding config."""
        self._phase = "warmup" if self._warmup_frames > 0 else "calibrating"
        self._warmup_counter = 0
        self._calibration_vals.clear()
        self._eyes_are_closed = False
        self._closed_since = None
        self._closed_duration = 0.0
        self._closed_frames = 0
        logger.info("Recalibration triggered")

    def reset(self) -> None:
        """Reset all engine state."""
        self._init_state()

    def process(self, face: FaceResult, fps: float = 30.0) -> FatigueMetrics:
        """Process a single frame's ``FaceResult`` and return updated fatigue metrics."""
        now = face.frame_timestamp if face.frame_timestamp > 0.0 else time.perf_counter()
        if self._last_ts is None:
            dt = 0.0
        else:
            dt = max(0.0, min(now - self._last_ts, 0.5))
        self._last_ts = now

        metrics = FatigueMetrics(
            left_ear=face.left_ear,
            right_ear=face.right_ear,
            threshold=self._threshold,
            calibration_done=self.is_calibrated,
            calibration_progress=self.calibration_progress,
            confidence=face.confidence,
            head_pitch=face.head_pitch,
            head_yaw=face.head_yaw,
            head_roll=face.head_roll,
            mar=face.mar,
            low_light_active=face.low_light_active,
            blink_count=self._blink_count,
            yawn_count=self._yawn_count,
        )

        if not face.detected:
            self._handle_face_lost(metrics, now)
            return metrics

        # Clamp EAR to valid physiological range
        raw_ear = float(
            np.clip(face.avg_ear, self.config.ear_min_valid, self.config.ear_max_valid)
        )
        if self._smoothed_ear is None:
            self._smoothed_ear = raw_ear
            self._prev_smoothed_ear = raw_ear
            velocity = 0.0
        else:
            self._prev_smoothed_ear = self._smoothed_ear
            self._smoothed_ear = self._alpha * raw_ear + (1.0 - self._alpha) * self._smoothed_ear
            velocity = (
                (self._smoothed_ear - self._prev_smoothed_ear) / dt if dt > 1e-4 else 0.0
            )

        metrics.avg_ear = raw_ear
        metrics.smoothed_ear = self._smoothed_ear
        metrics.ear_velocity = float(velocity)

        # Calibration phases
        if self._phase == "warmup":
            self._warmup_counter += 1
            self._ear_history.append(self._smoothed_ear)
            self._thr_history.append(self._threshold)
            if self._warmup_counter >= self._warmup_frames:
                self._phase = "calibrating"
            metrics.calibration_progress = self.calibration_progress
            metrics.state_machine_state = "CALIBRATING"
            return metrics

        if self._phase == "calibrating":
            self._calibration_vals.append(raw_ear)
            self._ear_history.append(self._smoothed_ear)
            self._thr_history.append(self._threshold)
            if len(self._calibration_vals) >= self._calibration_target:
                self._calibrate()
            metrics.calibration_done = self.is_calibrated
            metrics.calibration_progress = self.calibration_progress
            metrics.threshold = self._threshold
            metrics.state_machine_state = "OPEN" if self.is_calibrated else "CALIBRATING"
            return metrics

        # --- Active monitoring ---
        metrics.calibration_done = True
        metrics.calibration_progress = 1.0

        # Head-pose EAR compensation for moderate glancing down
        adj_threshold = self._threshold
        if (
            self.config.head_pose_adjustment
            and abs(face.head_pitch) > self.config.head_pitch_threshold
        ):
            factor = max(
                0.80,
                1.0 - (abs(face.head_pitch) - self.config.head_pitch_threshold) / 50.0,
            )
            adj_threshold *= factor
        metrics.threshold = adj_threshold

        # Eye closure state machine with hysteresis & frame gating
        if not self._eyes_are_closed:
            if raw_ear < adj_threshold:
                self._eyes_are_closed = True
                self._closed_since = now
                self._closed_duration = 0.0
                self._closed_frames = 1
                metrics.eye_state = EyeState.CLOSING
            else:
                metrics.eye_state = EyeState.OPEN
        else:
            if raw_ear > adj_threshold + self._hysteresis:
                dur_sec = now - (self._closed_since or now)
                dur_ms = dur_sec * 1000.0
                is_valid_blink = (
                    self._closed_frames >= self.config.blink_consecutive_frames
                    and self.config.blink_min_duration_ms <= dur_ms <= self.config.blink_max_duration_ms
                )
                if is_valid_blink:
                    self._blink_count += 1
                    self._blink_ts.append(now)
                    metrics.eye_state = EyeState.BLINKING
                else:
                    metrics.eye_state = EyeState.OPENING
                self._eyes_are_closed = False
                self._closed_since = None
                self._closed_duration = 0.0
                self._closed_frames = 0
            else:
                self._closed_duration = now - (self._closed_since or now)
                self._closed_frames += 1
                metrics.eye_state = EyeState.CLOSED

        metrics.eyes_closed_duration_sec = self._closed_duration
        metrics.consecutive_closed_frames = self._closed_frames
        metrics.state_machine_state = "CLOSED" if self._eyes_are_closed else "OPEN"

        # PERCLOS sliding window
        perclos = self._update_perclos(now, self._eyes_are_closed)
        metrics.perclos = perclos

        # Sustained yawn detection (MAR)
        is_yawning, yawn_rate = self._update_yawn(now, face.mar)
        metrics.is_yawning = is_yawning
        metrics.yawn_count = self._yawn_count
        metrics.yawn_rate_per_5min = yawn_rate

        # Sustained head-nod microsleep detection
        nod_duration, is_nodding = self._update_head_nod(now, face.head_pitch)
        metrics.head_nod_duration_sec = nod_duration
        metrics.is_head_nodding = is_nodding

        # Blink metrics (timestamp-deterministic)
        metrics.blink_count = self._blink_count
        metrics.blink_rate = self._compute_blink_rate(now)

        # Unified multi-modal fatigue score [0, 100] & highest-first escalation
        level, reasons = self._evaluate_drowsiness(
            dt=dt,
            closed_sec=self._closed_duration,
            perclos=perclos,
            yawn_rate=yawn_rate,
            is_yawning=is_yawning,
            nod_sec=nod_duration,
            is_nodding=is_nodding,
        )
        metrics.drowsiness_score = self._drowsiness_score
        metrics.drowsiness_level = level
        metrics.alert_reasons = reasons

        self._ear_history.append(self._smoothed_ear)
        self._thr_history.append(adj_threshold)
        return metrics

    def _perclos_ready(self) -> bool:
        """Return True once the PERCLOS window spans a statistically meaningful duration."""
        if len(self._perclos_window) < 30:
            return False
        span = self._perclos_window[-1][0] - self._perclos_window[0][0]
        min_span = min(5.0, self.config.perclos_window_sec * 0.5)
        return span >= min_span

    def _update_perclos(self, now: float, is_closed: bool) -> float:
        self._perclos_window.append((now, is_closed))
        cutoff = now - self.config.perclos_window_sec
        while self._perclos_window and self._perclos_window[0][0] < cutoff:
            self._perclos_window.popleft()
        if not self._perclos_window:
            return 0.0
        closed_count = sum(1 for _, closed in self._perclos_window if closed)
        return float(closed_count / len(self._perclos_window))

    def _update_yawn(self, now: float, mar: float) -> tuple[bool, float]:
        cutoff = now - self.config.yawn_window_sec
        while self._yawn_ts and self._yawn_ts[0] < cutoff:
            self._yawn_ts.popleft()

        if mar > self.config.yawning_threshold:
            if self._yawn_since is None:
                self._yawn_since = now
            held = now - self._yawn_since
            if (
                held >= self.config.yawn_min_duration_sec
                and not self._yawn_active
                and (now - self._yawn_last_counted_ts) >= self.config.yawn_cooldown_sec
            ):
                self._yawn_count += 1
                self._yawn_ts.append(now)
                self._yawn_active = True
                self._yawn_last_counted_ts = now
            is_yawning = held >= self.config.yawn_min_duration_sec * 0.5
        else:
            self._yawn_since = None
            self._yawn_active = False
            is_yawning = False

        yawn_rate = len(self._yawn_ts) * (300.0 / self.config.yawn_window_sec)
        return is_yawning, float(yawn_rate)

    def _update_head_nod(self, now: float, pitch: float) -> tuple[float, bool]:
        if pitch >= self.config.head_nod_pitch_deg:
            if self._nod_since is None:
                self._nod_since = now
            dur = now - self._nod_since
            self._nod_duration = dur
            return dur, dur >= self.config.head_nod_duration_sec
        self._nod_since = None
        self._nod_duration = 0.0
        return 0.0, False

    def _evaluate_drowsiness(
        self,
        dt: float,
        closed_sec: float,
        perclos: float,
        yawn_rate: float,
        is_yawning: bool,
        nod_sec: float,
        is_nodding: bool,
    ) -> tuple[DrowsinessLevel, list[str]]:
        # Dynamic fatigue score accumulator in [0, 100]
        if self._eyes_are_closed:
            self._drowsiness_score = min(100.0, self._drowsiness_score + 35.0 * dt)
        elif is_nodding:
            self._drowsiness_score = min(100.0, self._drowsiness_score + 20.0 * dt)
        elif is_yawning:
            self._drowsiness_score = min(100.0, self._drowsiness_score + 8.0 * dt)
        else:
            self._drowsiness_score = max(0.0, self._drowsiness_score - 18.0 * dt)

        # Ensure score also reflects sustained PERCLOS baseline once enough history exists
        perclos_ready = self._perclos_ready()
        if perclos_ready:
            perclos_floor = min(75.0, perclos * 180.0)
            if perclos >= self.config.perclos_warning_threshold:
                self._drowsiness_score = max(self._drowsiness_score, perclos_floor)

        reasons: list[str] = []
        level = DrowsinessLevel.NORMAL

        # 1. Continuous eye closure duration (highest priority first)
        if closed_sec >= self.config.drowsiness_emergency_sec:
            level = DrowsinessLevel.EMERGENCY
            reasons.append(f"eye_closure_{closed_sec:.1f}s")
        elif closed_sec >= self.config.drowsiness_alarm_sec:
            level = DrowsinessLevel.ALARM
            reasons.append(f"eye_closure_{closed_sec:.1f}s")
        elif closed_sec >= self.config.drowsiness_warning_sec:
            level = DrowsinessLevel.WARNING
            reasons.append(f"eye_closure_{closed_sec:.1f}s")

        # 2. PERCLOS (only meaningful after sufficient elapsed span in window)
        if perclos_ready:
            if perclos >= self.config.perclos_alarm_threshold:
                level = max(level, DrowsinessLevel.ALARM)
                reasons.append(f"high_perclos_{perclos * 100:.0f}%")
            elif perclos >= self.config.perclos_warning_threshold:
                level = max(level, DrowsinessLevel.WARNING)
                reasons.append(f"elevated_perclos_{perclos * 100:.0f}%")

        # 3. Head-nod microsleep
        if is_nodding:
            if nod_sec >= self.config.head_nod_duration_sec * 1.8:
                level = max(level, DrowsinessLevel.EMERGENCY)
            else:
                level = max(level, DrowsinessLevel.ALARM)
            reasons.append(f"head_nod_{nod_sec:.1f}s")

        # 4. Frequent yawning
        if yawn_rate >= 3.0:
            level = max(level, DrowsinessLevel.WARNING)
            reasons.append(f"frequent_yawning_{yawn_rate:.1f}/5m")

        # 5. Unified score escalation (strict highest-first order!)
        if self._drowsiness_score >= 85.0:
            if level < DrowsinessLevel.EMERGENCY:
                reasons.append(f"fatigue_score_{self._drowsiness_score:.0f}")
            level = max(level, DrowsinessLevel.EMERGENCY)
        elif self._drowsiness_score >= 60.0:
            if level < DrowsinessLevel.ALARM:
                reasons.append(f"fatigue_score_{self._drowsiness_score:.0f}")
            level = max(level, DrowsinessLevel.ALARM)
        elif self._drowsiness_score >= 35.0:
            if level < DrowsinessLevel.WARNING:
                reasons.append(f"fatigue_score_{self._drowsiness_score:.0f}")
            level = max(level, DrowsinessLevel.WARNING)

        return level, reasons

    def _handle_face_lost(self, metrics: FatigueMetrics, now: float) -> None:
        # Decay drowsiness gradually rather than snapping instantly
        metrics.eye_state = EyeState.UNKNOWN
        metrics.state_machine_state = "UNKNOWN"
        metrics.drowsiness_score = self._drowsiness_score
        metrics.blink_count = self._blink_count
        metrics.blink_rate = self._compute_blink_rate(now)
        metrics.yawn_count = self._yawn_count
        metrics.perclos = (
            sum(1 for _, c in self._perclos_window if c) / len(self._perclos_window)
            if self._perclos_window
            else 0.0
        )
        self._nod_since = None
        self._nod_duration = 0.0
        self._yawn_since = None
        self._yawn_active = False

    def _calibrate(self) -> None:
        vals = np.asarray(self._calibration_vals, dtype=np.float64)
        q1, q3 = np.percentile(vals, 25), np.percentile(vals, 75)
        iqr = q3 - q1
        # Reject blink dips on the lower tail while preserving normal open-eye spread
        lower = max(q1 - 1.5 * iqr, np.percentile(vals, 10))
        clean = vals[vals >= lower]
        if len(clean) < max(5, len(vals) // 4):
            clean = vals

        self._open_ear = float(np.median(clean))
        self._apply_sensitivity()
        self._phase = "adaptive"
        logger.info(
            "Calibrated: open_ear=%.4f threshold=%.4f hyst=%.4f (%d/%d samples)",
            self._open_ear,
            self._threshold,
            self._hysteresis,
            len(clean),
            len(vals),
        )

    def _compute_blink_rate(self, now: float) -> float:
        cutoff = now - self.config.blink_rate_window_sec
        while self._blink_ts and self._blink_ts[0] < cutoff:
            self._blink_ts.popleft()
        if len(self._blink_ts) < 2:
            return 0.0
        span = max(0.5, self._blink_ts[-1] - self._blink_ts[0])
        return float((len(self._blink_ts) - 1) / span * 60.0)


# Backward-compatible alias
AdaptiveEyeDetector = FatigueEngine
