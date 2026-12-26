"""User-writable model resolution and optional download helpers."""

from __future__ import annotations

import bz2
import logging
import shutil
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

DLIB_PREDICTOR_FILENAME = "shape_predictor_68_face_landmarks.dat"
DLIB_PREDICTOR_BZ2_URL = (
    "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
)


def _fallback_cache_dir() -> Path:
    return Path.home() / ".cache" / "drowsiness_detection" / "models"


def resolve_writable_models_dir(preferred: str | Path = "assets/models") -> Path:
    """Return a writable directory for storing ML model weights."""
    candidate = Path(preferred)
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe = candidate / ".write_probe"
        probe.touch()
        probe.unlink()
        return candidate
    except OSError:
        fallback = _fallback_cache_dir()
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def find_model_file(filename: str, preferred_dir: str | Path = "assets/models") -> Path | None:
    """Search known user-writable locations for an existing model file."""
    candidates = [
        Path(preferred_dir) / filename,
        Path("assets/models") / filename,
        _fallback_cache_dir() / filename,
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def _download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    logger.info("Downloading %s -> %s", url, destination)
    try:
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return destination


def ensure_yunet_model(
    preferred_dir: str | Path = "assets/models",
    auto_download: bool = True,
) -> Path:
    """Locate YuNet ONNX model or download it into a user-writable directory."""
    existing = find_model_file(YUNET_FILENAME, preferred_dir)
    if existing is not None:
        return existing

    # Also check bundled OpenCV data directory (read-only lookup only)
    try:
        import cv2

        cv2_data = Path(cv2.__file__).resolve().parent / "data" / YUNET_FILENAME
        if cv2_data.is_file() and cv2_data.stat().st_size > 0:
            return cv2_data
    except Exception:
        pass

    if not auto_download:
        raise FileNotFoundError(
            f"Missing {YUNET_FILENAME}. Run `python main.py --download-models` to fetch it."
        )

    target_dir = resolve_writable_models_dir(preferred_dir)
    return _download_file(YUNET_URL, target_dir / YUNET_FILENAME)


def ensure_dlib_predictor(preferred_dir: str | Path = "assets/models") -> Path:
    """Locate dlib 68-point shape predictor or raise a clear setup message."""
    existing = find_model_file(DLIB_PREDICTOR_FILENAME, preferred_dir)
    if existing is not None:
        return existing
    raise FileNotFoundError(
        f"Missing {DLIB_PREDICTOR_FILENAME}. "
        "Run `python main.py --download-models` to download and extract it into "
        f"`{Path(preferred_dir)}`."
    )


def download_dlib_shape_predictor(preferred_dir: str | Path = "assets/models") -> Path:
    """Download and decompress dlib's 68-point facial landmark predictor."""
    existing = find_model_file(DLIB_PREDICTOR_FILENAME, preferred_dir)
    if existing is not None:
        logger.info("dlib shape predictor already present at %s", existing)
        return existing

    target_dir = resolve_writable_models_dir(preferred_dir)
    bz2_path = target_dir / f"{DLIB_PREDICTOR_FILENAME}.bz2"
    dat_path = target_dir / DLIB_PREDICTOR_FILENAME

    _download_file(DLIB_PREDICTOR_BZ2_URL, bz2_path)
    tmp_dat = dat_path.with_suffix(".dat.part")
    try:
        with bz2.open(bz2_path, "rb") as src, tmp_dat.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp_dat.replace(dat_path)
    finally:
        if bz2_path.exists():
            bz2_path.unlink()
        if tmp_dat.exists():
            tmp_dat.unlink()

    logger.info("Extracted dlib shape predictor to %s", dat_path)
    return dat_path


def download_all_models(preferred_dir: str | Path = "assets/models") -> dict[str, Path]:
    """Download both YuNet and dlib shape predictor models."""
    yunet = ensure_yunet_model(preferred_dir, auto_download=True)
    predictor = download_dlib_shape_predictor(preferred_dir)
    return {"yunet": yunet, "dlib_predictor": predictor}
