# Scientific References & Open-Access Papers

This document catalogs the foundational papers, technical reports, and open-source models used in the **Driver Drowsiness Detection System**. Full BibTeX citations are available in [`docs/papers/references.bib`](papers/references.bib).

## Papers Included Locally (`docs/papers/`)

| Component | Paper | Local PDF | Size | Official Link / DOI |
|-----------|-------|-----------|-----:|---------------------|
| **Eye Aspect Ratio (EAR)** (`src/drowsiness_detection/geometry.py`) | Soukupová, T., & Čech, J. (2016). *Real-Time Eye Blink Detection using Facial Landmarks*. 21st Computer Vision Winter Workshop (CVWW). | [`Soukupova_Cech_2016_EAR_Blink_Detection.pdf`](papers/Soukupova_Cech_2016_EAR_Blink_Detection.pdf) | 4.63 MB | [CTU CMP PDF](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-CVWW-2016.pdf) |
| **YuNet Face Detector** (`src/drowsiness_detection/models.py`, `detectors.py`) | Wu, W., Peng, H., & Yu, S. (2023). *YuNet: A Tiny Millisecond-level Face Detector*. Machine Intelligence Research, 20(5), 656–665. | [`Wu_Peng_Yu_2023_YuNet.pdf`](papers/Wu_Peng_Yu_2023_YuNet.pdf) | 3.46 MB | [10.1007/s11633-023-1423-y](https://www.mi-research.net/en/article/doi/10.1007/s11633-023-1423-y) |
| **3D Head Pose (`cv2.solvePnP` / EPnP)** (`src/drowsiness_detection/geometry.py`) | Lepetit, V., Moreno-Noguer, F., & Fua, P. (2009). *EPnP: An Accurate O(n) Solution to the PnP Problem*. International Journal of Computer Vision, 81(2), 155–166. | [`Lepetit_MorenoNoguer_Fua_2009_EPnP.pdf`](papers/Lepetit_MorenoNoguer_Fua_2009_EPnP.pdf) | 1.09 MB | [10.1007/s11263-008-0152-6](https://doi.org/10.1007/s11263-008-0152-6) |
| **Haar-like Features & Integral Image** (`esp32_cam/`) | Viola, P., & Jones, M. (2001). *Rapid Object Detection using a Boosted Cascade of Simple Features*. CVPR 2001, I-511–I-518. | [`Viola_Jones_2001_Rapid_Object_Detection.pdf`](papers/Viola_Jones_2001_Rapid_Object_Detection.pdf) | 0.19 MB | [10.1109/CVPR.2001.990517](https://doi.org/10.1109/CVPR.2001.990517) |
| **Robust Real-Time Face Detection (Extended)** (`esp32_cam/`) | Viola, P., & Jones, M. J. (2004). *Robust Real-Time Face Detection*. International Journal of Computer Vision, 57(2), 137–154. | [`Viola_Jones_2004_IJCV_Extended.pdf`](papers/Viola_Jones_2004_IJCV_Extended.pdf) | 0.21 MB | [10.1023/B:VISI.0000013087.49260.fb](https://doi.org/10.1023/B:VISI.0000013087.49260.fb) |

## Additional Foundational References (External Links)

The following papers/reports could not be downloaded automatically due to publisher/server restrictions (HTTP 403/timeout) or book-chapter licensing. They are linked below to their official repositories:

| Component | Citation | Official Link / DOI |
|-----------|----------|---------------------|
| **dlib 68-Point Facial Landmarks** (`src/drowsiness_detection/models.py`, `detectors.py`) | Kazemi, V., & Sullivan, J. (2014). *One Millisecond Face Alignment with an Ensemble of Regression Trees*. CVPR 2014, 1867–1874. | [CVF Open Access](https://openaccess.thecvf.com/content_cvpr_2014/html/Kazemi_One_Millisecond_Face_2014_CVPR.html) · [10.1109/CVPR.2014.241](https://doi.org/10.1109/CVPR.2014.241) |
| **PERCLOS (P80) Validation** (`src/drowsiness_detection/fatigue_engine.py`) | Dinges, D. F., & Grace, R. C. (1998). *PERCLOS: A Valid Psychophysiological Measure of Alertness As Assessed by Psychomotor Vigilance*. FHWA Tech Brief `FHWA-MCRT-98-006`. | [USDOT ROSA P PDF](https://rosap.ntl.bts.gov/view/dot/113/dot_113_DS1.pdf) |
| **PERCLOS Original Definition** (`src/drowsiness_detection/fatigue_engine.py`) | Wierwille, W. W., Ellsworth, L. A., Wreggit, S. S., Fairbanks, R. J., & Kirn, C. L. (1994). *Research on Vehicle-Based Driver Status/Performance Monitoring*. NHTSA Report `DOT HS 808 247`. | NHTSA Technical Report `DOT HS 808 247` |
| **Mouth Aspect Ratio (MAR) / 68-Point Fatigue** (`src/drowsiness_detection/geometry.py`) | Deng, W., & Wu, R.-X. (2019). *Real-Time Driver-Drowsiness Detection System Using Facial Features*. IEEE Access, 7, 118727–118738. | [IEEE Xplore](https://ieeexplore.ieee.org/document/8809968) · [10.1109/ACCESS.2019.2936663](https://doi.org/10.1109/ACCESS.2019.2936663) |
| **CLAHE Low-Light Enhancement** (`src/drowsiness_detection/geometry.py`) | Zuiderveld, K. (1994). *Contrast Limited Adaptive Histogram Equalization*. Graphics Gems IV, Academic Press, 474–485. | [10.1016/B978-0-12-336156-1.50061-6](https://doi.org/10.1016/B978-0-12-336156-1.50061-6) |

## Pre-Trained Open-Source Model Sources

- **YuNet ONNX (`face_detection_yunet_2023mar.onnx`)**: [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- **dlib 68-point Shape Predictor (`shape_predictor_68_face_landmarks.dat`)**: [dlib.net](https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2)
