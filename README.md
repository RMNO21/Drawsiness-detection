# Driver Drowsiness Detection System v2.0

[![CI](https://github.com/RMNO21/Drawsiness-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/RMNO21/Drawsiness-detection/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![PySide6](https://img.shields.io/badge/UI-PySide6-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython/)

A **real-time, multi-modal driver fatigue monitoring system** built with Python, OpenCV (YuNet), dlib 68-point facial landmarks, and PySide6. Designed for high accuracy, deterministic testability, low-light resilience, and clean headless or desktop deployment.

<p align="center">
  <img width="508" height="309" alt="image" src="https://github.com/user-attachments/assets/6c49cf9f-2029-4c76-981f-6c288c862e6d" />

" />
</p>

## Why v2.0?

Version 2.0 transforms the project from a flat webcam script into a modular, prop-grade computer-vision package (`src/drowsiness_detection/`):

- **Multi-Modal Fatigue Fusion**: Combines **EAR** (eye closure), **PERCLOS (P80)** (rolling eyelid closure percentage), **MAR** (sustained yawn detection with refractory cooldown), and **3D Head Pose** (`cv2.solvePnP` pitch/yaw/roll + head-nod microsleep detection).
- **Adaptive Low-Light Pipeline**: Automatic luminance-gated gamma correction + **LAB-space CLAHE** enhancement for night driving and backlit cabins.
- **IQR-Calibrated Adaptive Thresholding**: Warmup + baseline calibration rejects blink outliers via interquartile range and compensates dynamically for moderate head pitch.
- **Discrete Escalation & Episode Telemetry**: Strictly ordered `NORMAL → WARNING → ALARM → EMERGENCY` alert engine with human-readable trigger reasons, WAV/synthesized audio alerts, and discrete episode counting with CSV/JSON export.
- **Dual Mode (Desktop GUI + Headless CLI)**: Modern dark PySide6 dashboard with live oscilloscope EAR graph, keyboard shortcuts, and video-file support — plus a headless CLI for batch video analysis (`--video`), model setup (`--download-models`), and reproducible synthetic benchmarking (`--benchmark`).
- **Zero-Shadowing Clean Package & CI**: No stdlib shadowing (replaced root `statistics.py`), user-writable model management (never writes into `site-packages`), lazy optional dependencies (`PySide6`/`pygame`), full pytest suite, Ruff linting, and cross-platform GitHub Actions CI (Linux Python 3.10–3.12 + Windows Python 3.11).

## Architecture

```mermaid
flowchart LR
    A["Camera / Video File"] --> B["Low-Light Enhancement<br/>(Gamma + LAB CLAHE)"]
    B --> C["YuNet Face Detector<br/>(ONNX)"]
    C --> D["dlib 68-Point Landmarks<br/>(Jump-Guarded EMA)"]
    D --> E["Geometry Extraction<br/>EAR • MAR • solvePnP Pose"]
    E --> F["FatigueEngine<br/>Calibration • Blink Filter<br/>PERCLOS • Yawn • Head Nod"]
    F --> G["Multi-Modal Escalation<br/>NORMAL → WARNING → ALARM → EMERGENCY"]
    G --> H["AlarmManager<br/>(WAV / Pre-cached Synth)"]
    G --> I["PySide6 Dashboard /<br/>Headless HUD Renderer"]
    G --> J["SessionMetrics<br/>(CSV / JSON Export)"]
```

## Mathematical Foundations

### Eye Aspect Ratio (EAR)

Using 6 landmarks per eye (`p0..p5`, Soukupová & Čech 2016):

$$\text{EAR} = \frac{\|p_1 - p_5\| + \|p_2 - p_4\|}{2\,\|p_0 - p_3\|}$$

### Mouth Aspect Ratio (MAR)

Using inner lip landmarks (`60..67`) for yawn detection:

$$\text{MAR} = \frac{\|p_{61} - p_{67}\| + \|p_{62} - p_{66}\| + \|p_{63} - p_{65}\|}{3\,\|p_{60} - p_{64}\|}$$

### PERCLOS (P80)

Percentage of frames inside a rolling window (`perclos_window_sec`, default 60s) where eyes are classified closed. Alerts trigger only after a statistically meaningful observation span (≥ 5s or 50% of window) to prevent transient blinks from skewing the ratio.

### Head Pose Estimation

`cv2.solvePnP` maps 6 canonical 3D facial points (nose tip, chin, eye corners, mouth corners) to normalized Euler angles `(pitch, yaw, roll)` with ±180° flip unwrapping.

## Quickstart

### 1. Install

```bash
git clone https://github.com/RMNO21/Drawsiness-detection.git
cd Drawsiness-detection

# Full desktop app (GUI + audio + CPU telemetry)
pip install -e ".[full]"

# Or headless core + dev/test tools (no PySide6/pygame required)
pip install -e ".[dev]"
```

### 2. Download Landmark Models

Models are stored in the user-writable `assets/models/` directory (with automatic fallback to `~/.cache/drowsiness_detection/models/`):

```bash
python main.py --download-models
```

### 3. Run

```bash
# Desktop PySide6 dashboard (webcam)
python main.py

# Headless video analysis with annotated MP4 + JSON report
python main.py --video drive.mp4 --output annotated.mp4 --report report.json

# Deterministic 6-scenario engine benchmark
python main.py --benchmark
```

When installed as a package, the `drowsiness-detect` console script is also available.

## Keyboard Shortcuts (Desktop GUI)

| Key | Action |
|-----|--------|
| `F5` | Start monitoring |
| `F6` | Stop monitoring |
| `F7` | Pause / Resume |
| `M` | Mute / Unmute audio alerts |
| `R` | Recalibrate baseline EAR |
| `Ctrl+O` | Open video file |
| `Ctrl+E` | Export session report (JSON / CSV) |

## Configuration

All parameters live in `AppConfig` (`settings.json`) with automatic validation and bounds clamping:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `camera_index` | `0` | Webcam device index |
| `low_light_enhancement` | `true` | Enable adaptive gamma + LAB CLAHE |
| `low_light_luma_threshold` | `65.0` | Luminance cutoff for low-light mode |
| `ear_calibration_frames` | `60` | Frames collected for IQR baseline calibration |
| `sensitivity` | `0.5` | `0.0` (conservative) → `1.0` (early trigger) |
| `blink_consecutive_frames` | `2` | Minimum closed frames for a valid blink |
| `perclos_window_sec` | `60.0` | Rolling PERCLOS window duration |
| `perclos_warning_threshold` | `0.15` | PERCLOS warning threshold (15%) |
| `perclos_alarm_threshold` | `0.25` | PERCLOS alarm threshold (25%) |
| `yawning_threshold` | `0.65` | Inner-mouth MAR threshold |
| `yawn_min_duration_sec` | `1.2` | Sustained mouth opening to count a yawn |
| `head_nod_pitch_deg` | `22.0` | Downward pitch threshold for nod detection |
| `drowsiness_warning_sec` | `0.8` | Continuous closure → `WARNING` |
| `drowsiness_alarm_sec` | `1.5` | Continuous closure → `ALARM` |
| `drowsiness_emergency_sec` | `2.5` | Continuous closure → `EMERGENCY` |
| `alarm_volume` | `0.7` | Audio volume (`0.0`–`1.0`) |

## Synthetic Engine Benchmark

Measured on Linux (Python 3.14) via `python3 main.py --benchmark` (core `FatigueEngine` + `SessionMetrics`, excluding camera/CNN inference):

| Scenario | Frames | Max Level | Avg Latency | Result | Detail |
|----------|-------:|-----------|------------:|--------|--------|
| `alert_baseline` | 300 | `NORMAL` | 12.9 µs | PASS | `blinks=0` |
| `blinks_and_glitch_filter` | 146 | `NORMAL` | 11.8 µs | PASS | `blinks=3/3` (1-frame glitch rejected) |
| `microsleep_escalation` | 115 | `EMERGENCY` | 12.8 µs | PASS | `W/A/E=1/1/1` discrete episodes |
| `perclos_fatigue` | 450 | `ALARM` | 15.6 µs | PASS | Sustained multi-cycle closure |
| `yawn_fatigue` | 570 | `WARNING` | 14.3 µs | PASS | `yawns=3/3` with cooldown |
| `head_nod_microsleep` | 85 | `ALARM` | 11.5 µs | PASS | Sustained downward pitch |

**Aggregate:** 1,666 frames in **23.24 ms** (**71,701 FPS**, **13.9 µs/frame**) — **ALL PASSED**.

## Project Structure

```text
.
├── main.py                                # Thin launcher (preserves `python main.py`)
├── pyproject.toml                         # Packaging, optional extras, pytest & ruff config
├── requirements.txt                       # Full runtime dependencies
├── CHANGELOG.md                           # Release history
├── assets/
│   ├── dashboard_preview.png              # GUI screenshot
│   └── sounds/                            # Progressive WAV alert tones
├── docs/
│   ├── ARCHITECTURE.md                    # System design & module responsibilities
│   ├── EAR_GEOMETRY_ARCHITECTURE.md       # EAR, MAR, PERCLOS & solvePnP math
│   ├── LOW_LIGHT_VISION_GUIDE.md          # Night driving & CLAHE guide
│   └── TROUBLESHOOTING.md                 # Setup, webcam & calibration guide
├── src/drowsiness_detection/
│   ├── config.py                          # Validated AppConfig JSON loader
│   ├── geometry.py                        # Pure EAR, MAR, solvePnP, low-light CLAHE
│   ├── models.py                          # User-writable YuNet & dlib model manager
│   ├── detectors.py                       # YuNet + dlib FaceDetector pipeline
│   ├── fatigue_engine.py                  # Multi-modal FatigueEngine state machine
│   ├── metrics.py                         # SessionMetrics discrete episode tracking
│   ├── alarm.py                           # WAV + pre-cached synth AlarmManager
│   ├── camera.py                          # Webcam & video file VideoSource
│   ├── renderer.py                        # OpenCV landmarks & HUD overlay
│   ├── logger.py                          # Rotating file + console logging
│   ├── cli.py                             # CLI (--video, --benchmark, --download-models)
│   └── gui/
│       ├── app.py                         # Dark-theme PySide6 dashboard
│       └── ear_graph.py                   # Real-time EAR/threshold oscilloscope widget
└── tests/
    ├── test_geometry.py
    ├── test_fatigue_engine.py
    ├── test_metrics_and_alarm.py
    └── test_config_and_cli.py
```

## Testing

```bash
pytest -v
python main.py --benchmark
```

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [EAR, MAR & Head Pose Geometry](docs/EAR_GEOMETRY_ARCHITECTURE.md)
- [Low-Light Vision Guide](docs/LOW_LIGHT_VISION_GUIDE.md)
- [Troubleshooting Guide](docs/TROUBLESHOOTING.md)
- [Scientific References & Papers](docs/REFERENCES.md) ([BibTeX](docs/papers/references.bib))

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Author, Dossier & Citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25700011.svg)](https://doi.org/10.5281/zenodo.25700011)


- **Author:** [Raman Tondro (رامان تندرو / RMNO21)](https://rmno21.github.io/) — Computer Engineering @ Shiraz University
- **Official Project Dossier:** [Drawsiness-detection Technical Dossier](https://rmno21.github.io/projects/drawsiness-detection.html)
- **Verified Identities:** [ORCID](https://orcid.org/0009-0008-3052-1874) · [Wikidata (Q141601053)](https://www.wikidata.org/wiki/Q141601053) · [Google Scholar](https://scholar.google.com/citations?user=Imj4YjEAAAAJ) · [OpenAlex](https://openalex.org/A5168784691) · [YouTube (@RMNT21)](https://www.youtube.com/@RMNT21)

If you use or reference this project, please cite it using the repository's [`CITATION.cff`](CITATION.cff) file (GitHub's **Cite this repository** button).
