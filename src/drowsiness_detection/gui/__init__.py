"""PySide6 desktop dashboard package."""

from __future__ import annotations

__all__ = ["DrowsinessApp", "EARGraphWidget"]


def __getattr__(name: str):
    if name == "DrowsinessApp":
        from drowsiness_detection.gui.app import DrowsinessApp

        return DrowsinessApp
    if name == "EARGraphWidget":
        from drowsiness_detection.gui.ear_graph import EARGraphWidget

        return EARGraphWidget
    raise AttributeError(name)
