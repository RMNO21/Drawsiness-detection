"""Root launcher preserving `python main.py` compatibility."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from drowsiness_detection.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
