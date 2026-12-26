# ESP32-CAM Drowsiness & Gaze Monitor (v6.0)

Standalone, zero-PC **AI-Thinker ESP32-CAM (OV2640) + ILI9341 320×240 SPI TFT** firmware powered by an **`O(1)` Integral-Image Haar Eye-Pair Detector + Sclera (White-of-Eye) & Gaze-Off-Road Tracker**.

Verified live inside the [Velxio ESP32-CAM Simulator](https://velxio.dev/esp32-cam-simulator/) even with **`PSRAM: 0 B`**.

## Why v6.0 Works (Zero `YCbCr` Skin-Color Dependency!)

Earlier color-based heuristics (`YCbCr`) could be fooled by warm walls, curtains, or uneven lighting. **v6.0 eliminates skin color entirely** and locks onto the unique optical signature of open human eyes looking at the road:

**`[White Low-Saturation Sclera] — [Dark Pupil/Iris] — [White Low-Saturation Sclera]`**

1. **Anti-Aliased `80×60` Luma + `O(1)` Integral Image (`19.7 KB`):**
   - `2×2` box-averaged luminance cancels OV2640 JPEG blocking noise and enables constant-time (`4` additions) Haar box evaluations.
2. **Multi-Scale Haar-Like Eye-Pair Detector:**
   - Scans across eye scales and inter-ocular spacings for symmetric bright-dark-bright triplets with cheek support below (rejecting eyebrows, walls, and curtains).
3. **Sclera (White-of-Eye) + Iris Triplet Tracking:**
   - Identifies white-of-eye pixels (bright + low chroma saturation) flanking each iris and highlights them in **bright green** live on the TFT preview.
   - Freezes eye anchors during closure so boxes never jump onto eyebrows.
4. **Horizontal Gaze (`EYES OFF ROAD`) Distraction Alert:**
   - Computes `gaze = (sclera_L - sclera_R) / (sclera_L + sclera_R)` and displays a live `L <---|---> R` gaze bar. Looking away (`|gaze| >= 0.48` for `>= 1.2s`) triggers **`OFFROAD`**.
5. **Trimmed-Mean Quality Calibration & Escalation:**
   - Locks `16` clean eye-pair frames (rejecting weak/unstable frames), tracks `PERCLOS`, rejects 1-frame blink glitches, and escalates `ROAD OK → OFFROAD / WARNING → ALARM → WAKEUP!`.

## Verified Velxio Simulator Results (`PSRAM: 0 B`)

- **Build:** `✓ Compilation successful` (**0 errors, 0 warnings**, `357,168 B` / **11%** flash used, **89%** free)
- **Free Heap:** `311,768 B` boot → **`208,464 B`** active (flat `207,956 B` across frames `12..34`, **zero heap leak**)
- **Calibration:** `16/16` locked with only `1` rejected frame (`L:81% / R:82%`, `SCLERA: 94%`, `gaze: +0.03`, `ROAD OK`)
- **Live FPS:** **`2.1 – 2.9 FPS`** (software-emulated SPI in browser; much faster on real ESP32-CAM hardware)

## Serial Commands (`115200` baud)

| Key | Action |
|-----|--------|
| `r` | Trigger fresh recalibration |
| `s` | Toggle bright-green sclera pixel overlay |
| `+` | Increase sensitivity (`closed_thr_pct + 3%`) |
| `-` | Decrease sensitivity (`closed_thr_pct - 3%`) |

## Pinout (Matches Velxio `esp32cam-lcd-preview` Example)

| Peripheral | Pins |
|------------|------|
| **OV2640 Camera** | `PWDN=32`, `RESET=-1`, `XCLK=0`, `SIOD=26`, `SIOC=27`, `Y9..Y2=35,34,39,36,21,19,18,5`, `VSYNC=25`, `HREF=23`, `PCLK=22` |
| **ILI9341 320×240 TFT (VSPI)** | `CS=15`, `DC=14`, `RST=2`, `MOSI=13`, `SCK=12` |
| **Flash LED / Buzzer** | `GPIO 4` (LED) / `GPIO 16` (optional buzzer) |
