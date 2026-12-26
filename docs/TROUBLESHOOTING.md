# Troubleshooting Guide

## Installation & Model Setup

### Missing `shape_predictor_68_face_landmarks.dat`
Run:
```bash
python main.py --download-models
```
This downloads both YuNet ONNX and dlib's 68-point predictor into `assets/models/` (or `~/.cache/drowsiness_detection/models/` if the repo directory is read-only).

### `PySide6` or `pygame` not installed
- Install full desktop dependencies: `pip install -e ".[full]"`
- Or use headless modes without GUI/audio:
  - `python main.py --benchmark`
  - `python main.py --video input.mp4 --output out.mp4 --report report.json`

### `dlib` build fails on Linux or Windows
- Linux: install `cmake`, `build-essential`, and `python3-dev` before `pip install dlib`.
- Windows: prefer Python 3.10–3.12 prebuilt wheels or install via conda-forge (`conda install -c conda-forge dlib`).

## Runtime Issues

### Frequent false `WARNING` / `ALARM` triggers
1. Press `R` to recalibrate while looking straight ahead with eyes naturally open.
2. Lower the **Sensitivity** slider (moves threshold closer to `0.60x` open EAR and widens hysteresis).
3. Ensure lighting illuminates both eyes evenly; strong side shadows lower landmark accuracy.

### Blinks not counted
- Verify `blink_consecutive_frames` matches your camera frame rate (at 15 FPS, a 150ms blink spans ~2 frames; at 30 FPS it spans ~4–5 frames).
- Single-frame drops are intentionally rejected as landmark jitter.

### Camera cannot be opened
- Try another `camera_index` (`0`, `1`, `2`) in `settings.json`.
- Close other apps currently holding the webcam (Zoom, OBS, browser tabs).
- Test offline detection anytime with `--video path/to/clip.mp4`.
