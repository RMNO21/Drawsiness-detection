# EAR, MAR & Head Pose Geometry

This guide documents the geometric features extracted from dlib's 68-point facial landmark layout in `src/drowsiness_detection/geometry.py`.

## 1. Eye Aspect Ratio (EAR)

Following Soukupová & Čech (2016), each eye uses 6 ordered landmarks:
- Left eye: `[36, 37, 38, 39, 40, 41]`
- Right eye: `[42, 43, 44, 45, 46, 47]`

$$\text{EAR} = \frac{\|p_1 - p_5\| + \|p_2 - p_4\|}{2\,\|p_0 - p_3\|}$$

- Open eyes typically fall between `0.26` and `0.36` depending on facial geometry.
- Closed eyes typically drop below `0.18`.
- **Adaptive Calibration**: `FatigueEngine` collects open-eye frames, rejects lower-tail blink dips via the interquartile range (`max(Q1 - 1.5 * IQR, P10)`), and computes the median open-eye EAR.

### Sensitivity & Hysteresis Mapping

Sensitivity `s ∈ [0, 1]` maps monotonically so higher sensitivity always triggers earlier:

- `threshold = open_ear * (0.60 + 0.24 * s)` (from `0.60x` conservative to `0.84x` aggressive)
- `hysteresis = open_ear * (0.08 - 0.05 * s)` (wider deadband at low sensitivity prevents chatter)

## 2. Mouth Aspect Ratio (MAR)

Yawn detection uses the 8 inner-lip landmarks `[60..67]`:

$$\text{MAR} = \frac{\|p_{61} - p_{67}\| + \|p_{62} - p_{66}\| + \|p_{63} - p_{65}\|}{3\,\|p_{60} - p_{64}\|}$$

To prevent false positives from speech or brief smiles, a yawn is counted only when `MAR > yawning_threshold` (default `0.65`) continuously for `>= yawn_min_duration_sec` (default `1.2s`), followed by a `yawn_cooldown_sec` (default `4.0s`) refractory period.

## 3. Temporal Smoothing & Velocity

- **Landmarks**: Jump-guarded EMA (`landmark_ema_alpha = 0.4`) smooths per-frame jitter while snapping immediately if the face center jumps by > 30% of bbox scale.
- **EAR Velocity**: Computed from consecutive smoothed EAR samples over elapsed timestamp `dt`:

$$\dot{\text{EAR}} = \frac{\text{EAR}_{\text{smooth}, t} - \text{EAR}_{\text{smooth}, t-1}}{\Delta t}$$

Negative spikes indicate rapid eyelid closure; positive spikes indicate reopening.

## 4. 3D Head Pose (`cv2.solvePnP`)

Six canonical 3D model points matching landmarks `[30, 8, 36, 45, 48, 54]` (nose tip, chin, outer eye corners, mouth corners) are solved against an approximated pinhole camera matrix (`f = frame_width`, principal point at frame center). `cv2.RQDecomp3x3` extracts Euler angles normalized to `[-90°, 90°]` to eliminate ±180° flips.

- Moderate downward glances attenuate the EAR threshold slightly (capped at `0.80x`) to reduce false alarms.
- Sustained deep downward nods (`pitch >= head_nod_pitch_deg` for `>= head_nod_duration_sec`) escalate to `ALARM` / `EMERGENCY` independently of eye visibility.

## References

For full citations, BibTeX entries, and downloaded open-access papers, see [Scientific References & Open-Access Papers](REFERENCES.md) and [`papers/references.bib`](papers/references.bib).
