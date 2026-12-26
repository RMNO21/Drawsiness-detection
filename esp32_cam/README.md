# ESP32-CAM Optimal Drowsiness Detection Firmware (v3.0)

Ultra-low-RAM, zero-leak Arduino C++ firmware engineered specifically for the **AI-Thinker ESP32-CAM (OV2640)** using a **YCbCr skin-color face tracker + eyebrow-resistant pupil crosshair locator + multi-feature vertical/horizontal EAR proxy**.

## v3.0 Algorithm Pipeline (vs. v2.1)

Version 3.0 completely replaces the fixed-ROI horizontal-edge heuristic (`v2.1`, which could lock onto eyebrows or glasses) with a 3-stage anatomical CV pipeline:

1. **YCbCr Skin-Color Face Tracker (`80×60` subsampled):**
   - Segments skin pixels using lighting-robust BT.601 `YCbCr` (`Cb ∈ [75, 130]`, `Cr ∈ [131, 178]`).
   - Extracts the dominant contiguous face bounding box `(fx, fy, fw, fh)` via row/column histograms and smooths it with EMA.
2. **Eyebrow-Resistant Dual-Eye / Pupil Center Locator:**
   - Inside the anatomical upper-face left/right zones, scores dark pupil/iris cores flanked horizontally by brighter sclera/skin and bounded below by cheek skin — suppressing eyebrow false locks.
3. **Multi-Feature Embedded EAR Proxy (`0..100` Openness Score):**
   - **Vertical/Horizontal Aperture Ratio (`v_span / h_span`)**: direct embedded proxy for Eye Aspect Ratio.
   - **Adaptive Dark Iris Ratio**: fraction of pixels below local 75th-percentile sclera/skin brightness (lighting-invariant).
   - **Local Contrast (`stddev`)**: high when dark pupil + bright sclera are visible, low on closed uniform eyelid.
   - Bilateral fusion (`0.60 * avg + 0.40 * min`) resists single-eye shadows while catching symmetric closure.
4. **Differential TFT Rendering:**
   - Draws only the **1 new sparkline column** per frame and throttles text panel updates to `4 Hz` for higher FPS and fewer SPI stalls.

## Embedded Engineering Trade-offs

Running dlib's 68-point facial landmark predictor (~99 MB) or CNN face detectors on a 240 MHz ESP32-CAM with 520 KB SRAM is not viable for real-time safety. This edition deliberately optimizes the algorithm for microcontrollers:

| Feature | Desktop Python v2.0 | ESP32-CAM Edition v2.1 | Rationale |
|---------|--------------------|------------------------|-----------|
| Face & Eye Localization | YuNet + dlib 68-pt | Edge-projection eye-band ROI | Zero ML model flash footprint |
| Eye Closure Signal | 6-pt Euclidean **EAR** | **EOS** (dark pupil/iris % + `\|Gy\|` edge energy) | Fast integer math directly on `RGB565` |
| Luma Buffer | Separate array | **Eliminated** (inline BT.601 from `RGB565`) | Saves **19.2 KB** internal DRAM |
| Mouth / Yawn (`MAR`) | ✅ Inner-lip MAR | ❌ Removed | Saves CPU & avoids mouth-occlusion false alarms |
| 3D Head Pose (`solvePnP`) | ✅ Pitch / Yaw / Roll | ❌ Removed | Saves floating-point matrix solver overhead |
| Low-Light Boost | LAB-space CLAHE | Precomputed integer Gamma LUT (`0.58`) | Instantaneous 1-lookup-per-pixel enhancement |
| PERCLOS | 60s deque | 120-byte circular ring buffer | Fixed 120 B RAM footprint |
| Blink Glitch Filter | `>= 2` frames, `60–500 ms` | `>= 2` frames, `60–500 ms` | Identical noise rejection |
| Escalation Logic | `NORMAL → WARNING → ALARM → EMERGENCY` | Identical highest-first state machine | Consistent safety behavior |

## Verified Velxio Simulator Results (`PSRAM: 0 B`)

Tested live on `https://velxio.dev/example/esp32cam-lcd-preview`:
- **Build:** `✓ Compilation successful` (`356,256 B` / **11%** flash used, **89%** free, 0 warnings)
- **Boot Free Heap:** `311,664 B`
- **Active Free Heap** (after `esp_camera_init` + `rgb565_buf`): **`228,844 B`** (zero heap leak across frames)
- **Live Output:** Color `160×120` preview with dual cyan eye-ROI overlays, live `EOS` sparkline + threshold line, and `[EOS]` UART telemetry at `115200` baud.

## Memory Footprint

- Static working state (`gamma_lut`, `eos_hist`, `perclos_ring`): **`< 1 KB` DRAM**
- Single `rgb565_buf[160 * 120]` allocated **once** after `esp_camera_init()` (uses `ps_malloc` when PSRAM is present, else `malloc`): **38.4 KB**

## Pinout (Matches Velxio `esp32cam-lcd-preview` Example)

| Peripheral | Pin Mapping |
|------------|-------------|
| **OV2640 Camera** | `PWDN=32`, `RESET=-1`, `XCLK=0`, `SIOD=26`, `SIOC=27`, `Y9..Y2=35,34,39,36,21,19,18,5`, `VSYNC=25`, `HREF=23`, `PCLK=22` |
| **ILI9341 320×240 TFT (VSPI)** | `CS=15`, `DC=14`, `RST=2`, `MOSI=13`, `SCK=12` |
| **Flash LED Alert** | `GPIO 4` (set `ENABLE_FLASH_ALERT 0` if too bright on real hardware) |
| **Optional Buzzer** | `GPIO 16` |

## Running in Velxio Simulator

1. Open [Velxio ESP32-CAM + ILI9341 Example](https://velxio.dev/example/esp32cam-lcd-preview).
2. Replace `sketch.ino` with [`drowsiness_esp32cam.ino`](drowsiness_esp32cam.ino).
3. Ensure `libraries.json` includes `Adafruit GFX Library`, `Adafruit BusIO`, and `Adafruit ILI9341`.
4. Click **Compile** (`Ctrl+B`), then **Run**.
5. Click **"Use webcam as ESP32-CAM camera"** on the ESP32-CAM board toolbar to test live on your face, and open the **Serial Monitor** (`115200` baud) to inspect live `[EOS]` telemetry.

## Calibration & Alert Thresholds

- **Calibration**: First `30` active frames are sorted and trimmed (`[20%..90%]`) to ignore accidental blinks.
- **`WARNING`**: Eyes closed `>= 0.8s` **or** `PERCLOS >= 15%`.
- **`ALARM`**: Eyes closed `>= 1.5s` **or** `PERCLOS >= 25%`.
- **`EMERGENCY`**: Eyes closed `>= 2.5s` (`WAKE UP!` banner on TFT + rapid LED/buzzer strobe).
