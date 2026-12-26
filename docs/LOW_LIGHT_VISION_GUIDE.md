# Low-Light Vision & Night-Driving Guide

Night cabins, tunnels, and backlit dashboards degrade face detection and facial landmark stability. Version 2.0 includes an automatic low-light enhancement pipeline in `src/drowsiness_detection/geometry.py`.

## Automatic Gamma + LAB CLAHE Pipeline

On each frame (when `low_light_enhancement = true`):

1. Convert BGR frame to **CIE LAB** color space so luminance (`L`) is adjusted independently of chrominance (`A`, `B`).
2. Compute mean luminance across `L`.
   - If `mean_luma >= low_light_luma_threshold` (default `65.0`), skip enhancement with zero distortion overhead.
3. For dark frames:
   - Compute adaptive gamma: $\gamma = \text{clip}\left(\frac{\ln(110/255)}{\ln(\text{mean\_luma}/255)}, 0.35, 0.85\right)$ and apply via a 256-entry lookup table (`cv2.LUT`).
   - Apply **CLAHE** (`clipLimit=2.5`, `tileGridSize=(8, 8)`) to the gamma-corrected `L` channel to recover local eye-contour contrast without amplifying flat-region sensor noise.
4. Merge back to BGR and flag `low_light_active = True` in `FaceResult`, `FatigueMetrics`, and the HUD badge (`LOW-LIGHT CLAHE`).

## Practical Camera Recommendations

- **Positioning**: Place the camera slightly below eye level, centered on the dashboard or windshield mount, so eyelids are clearly visible without steering-wheel occlusion.
- **Infrared (IR) Cameras**: For true zero-lux night operation, use an 850nm or 940nm IR webcam with an IR-pass filter. Because IR frames are monochrome/low-saturation, disable color assumptions and tune `low_light_luma_threshold` between `50` and `75`.
- **Eyeglasses & Glare**: Polarized or anti-reflective coatings reduce specular highlights. If glare causes occasional single-frame EAR spikes, keep `blink_consecutive_frames >= 2` and adjust `landmark_ema_alpha` down to `0.3`.
