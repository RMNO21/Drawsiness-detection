# System Architecture

This document describes the modular architecture of **Driver Drowsiness Detection System v2.0** (`src/drowsiness_detection/`).

## Design Principles

1. **Pure Core Separation**: Geometry (`geometry.py`) and fatigue logic (`fatigue_engine.py`) have zero dependencies on `PySide6`, `pygame`, or webcam hardware, enabling deterministic unit tests and headless CI verification.
2. **Lazy Optional Backends**: `PySide6`, `pygame`, and `dlib` are imported only when GUI, audio playback, or live landmark inference are requested.
3. **User-Writable Model Storage**: Model files resolve under `assets/models/` with automatic fallback to `~/.cache/drowsiness_detection/models/` — never mutating Python's `site-packages`.
4. **Discrete Episode Accounting**: `SessionMetrics` records state transitions into `WARNING`, `ALARM`, and `EMERGENCY` rather than inflating counts with raw frame totals.

## Module Map

| Module | Responsibility |
|--------|----------------|
| `config.py` | `AppConfig` dataclass, bounds clamping (`validate()`), safe JSON load/save. |
| `geometry.py` | Pure functions: `compute_ear`, `compute_mar`, `estimate_head_pose`, `enhance_low_light`. |
| `models.py` | Locates and optionally downloads YuNet ONNX and dlib 68-point predictor weights. |
| `detectors.py` | `FaceDetector` combining YuNet detection, dlib landmarks, and jump-guarded EMA smoothing. |
| `fatigue_engine.py` | `FatigueEngine` managing calibration, hysteresis blink detection, EAR velocity, PERCLOS, yawn detection, head-nod detection, and highest-first escalation. |
| `metrics.py` | `SessionMetrics` tracking FPS deque, discrete episodes, alert event log, CSV/JSON export. |
| `alarm.py` | `AlarmManager` with WAV asset loading, pre-cached harmonic synthesis fallback, mute/volume control, and proper reset to `NORMAL`. |
| `camera.py` | `VideoSource` context manager supporting webcams and video files (with optional looping). |
| `renderer.py` | OpenCV telemetry overlay, landmarks, calibration bar, PERCLOS gauge, and alert banners. |
| `cli.py` | CLI dispatcher (`--benchmark`, `--video`, `--download-models`, or PySide6 GUI). |
| `gui/` | `DrowsinessApp` dashboard and `EARGraphWidget` oscilloscope plot. |

## Escalation Priority

On every processed frame after calibration, `FatigueEngine._evaluate_drowsiness` fuses four independent fatigue signals and checks highest severity first (`EMERGENCY` → `ALARM` → `WARNING` → `NORMAL`):

1. **Continuous eye closure duration** (`drowsiness_warning_sec`, `drowsiness_alarm_sec`, `drowsiness_emergency_sec`).
2. **Rolling PERCLOS (P80)** once the observation window spans at least `min(5.0s, 0.5 * perclos_window_sec)` and contains ≥ 30 frames.
3. **Sustained head-nod pitch** (`head_pitch >= head_nod_pitch_deg` held for `head_nod_duration_sec`).
4. **Frequent yawning** (rolling yawn rate ≥ 3 yawns / 5 minutes).
5. **Unified fatigue score** (0–100 accumulator combining all active indicators).

Every alert returns explicit `alert_reasons` (for example `["eye_closure_1.6s", "high_perclos_29%"]`) for auditability in both the HUD and exported JSON reports.
