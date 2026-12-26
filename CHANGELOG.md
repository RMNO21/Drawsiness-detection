# Changelog

## v2.0.0 — 2026-12-26

### Added
- Modern `src/drowsiness_detection/` package layout with `pyproject.toml`, optional extras (`gui`, `audio`, `full`, `dev`), and `drowsiness-detect` console script.
- Pure geometry & image enhancement module (`geometry.py`): `compute_ear`, `compute_mar`, normalized `estimate_head_pose`, and adaptive gamma + LAB CLAHE `enhance_low_light`.
- Multi-modal `FatigueEngine` adding rolling **PERCLOS (P80)** with minimum-span guard, sustained **MAR yawn detection** with refractory cooldown, **head-nod microsleep detection**, live calibration progress, `recalibrate()`, and human-readable `alert_reasons`.
- User-writable model manager (`models.py`) with `--download-models` CLI flag (never writes into `site-packages`).
- Unified `VideoSource` supporting both webcams and video files (with looping).
- Headless CLI (`--video`, `--output`, `--report`, `--benchmark`, `--json`) and 6-scenario synthetic benchmark.
- Modernized dark-theme PySide6 dashboard with keyboard shortcuts (`F5`/`F6`/`F7`/`M`/`R`/`Ctrl+O`/`Ctrl+E`), PERCLOS bar, yawn telemetry, calibration progress bar, and video-file loading.
- Cross-platform GitHub Actions CI matrix (Ubuntu Python 3.10–3.12 + Windows Python 3.11) running syntax compilation, Ruff linting, `pytest`, and `--benchmark`.
- Full automated test suite (`tests/`, 21 tests).
- Comprehensive engineering documentation in `docs/` and rewritten `README.md`.

### Fixed
- Removed root `statistics.py` that shadowed Python's standard library `statistics` module (replaced with `metrics.SessionMetrics`).
- Fixed inverted sensitivity formula so higher sensitivity now monotonically raises the EAR threshold (triggers earlier).
- Fixed dead `elif` branches in drowsiness score escalation by evaluating highest severity first (`EMERGENCY` → `ALARM` → `WARNING`).
- Fixed missing `ear_velocity`, `left_ear`, and `right_ear` population in metrics output.
- Fixed `blink_rate()` using wall-clock time instead of frame timestamps.
- Fixed `blink_consecutive_frames` and `blink_min_duration_ms` never being enforced.
- Fixed `AlarmManager._level` never resetting to `NORMAL` after an alert cleared.
- Fixed BGR-vs-RGB hex color swap in the GUI state indicator label.
- Replaced frame-inflated alert counters with discrete episode transition counters and bounded FPS sampling deque.
- Pre-cached synthesized alarm tones instead of regenerating PCM buffers on every trigger.
