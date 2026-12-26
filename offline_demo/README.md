# Offline ESP32-CAM Kiosk Presentation Harness

A self-contained, zero-external-network-dependency presentation harness that wraps the real host webcam inference engine inside an ESP32-CAM-style dark monitor dashboard.

> **Transparency Note:** Inference runs on the **host machine** (browser webcam engine / optional Python backend), while the UI emulates an embedded ESP32-CAM monitor (status LEDs, heap/FPS badges, serial console).

## Features

1. **Offline Bundler (`download_bundle.py`)**:
   - Localizes or data-URI-inlines CSS, JS, images, fonts, and WASM assets from any local HTML file or HTTP(S) URL.
   - Emits `bundle/manifest.json` with SHA-256 hashes and explicitly lists any un-inlinable external URLs under `missing_assets` (never fails silently).
2. **Decoupled Sandbox Architecture**:
   - Original engine HTML keeps all its DOM IDs and event hooks intact inside a sandboxed `<iframe>` (`bundle/app.html`).
   - Debug overlays (eye boxes, sclera mask, landmarks) are **hidden by default** (`?overlays=0`) while the full background CV pipeline stays active. Toggle anytime via the **Overlays** button.
3. **Dual Presentation Modes**:
   - **Live Webcam Engine**: real-time capture via `getUserMedia`.
   - **Recorded Replay (`?demo=1`)**: deterministic offline telemetry replay from `replay_data.json` so presentations never break without a camera.

## Quickstart

```bash
# 1. Build offline bundle (works on any HTML file or URL)
python3 offline_demo/download_bundle.py

# Or bundle another single-file HTML project:
python3 offline_demo/download_bundle.py --input path/to/app.html --out offline_demo/bundle

# 2. Launch local server (Live Webcam mode)
./offline_demo/run_demo.sh --open

# Or launch directly in Recorded Replay mode (?demo=1)
./offline_demo/run_demo.sh --demo --open
```

The bundle manifest is also exposed at `http://127.0.0.1:8080/api/manifest`.
