"""Real-time EAR history chart widget for PySide6."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class EARGraphWidget(QWidget):
    """Dark-theme oscilloscope-style chart showing EAR vs adaptive threshold."""

    def __init__(self, parent=None, history_length: int = 120) -> None:
        super().__init__(parent)
        self._data: list[float] = []
        self._thresholds: list[float] = []
        self._threshold = 0.21
        self._perclos = 0.0
        self._max = max(20, history_length)
        self.setMinimumSize(220, 125)

    def update_data(
        self,
        data: list[float],
        threshold: float,
        threshold_history: list[float] | None = None,
        perclos: float = 0.0,
    ) -> None:
        self._data = data[-self._max :]
        self._threshold = threshold
        self._thresholds = (threshold_history or [])[-self._max :]
        self._perclos = perclos
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h, m = self.width(), self.height(), 8
        pw, ph = max(1, w - 2 * m), max(1, h - 2 * m)

        p.fillRect(self.rect(), QColor(24, 24, 30))
        p.setPen(QPen(QColor(52, 52, 66), 1))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 6, 6)

        if not self._data:
            p.setPen(QColor(130, 130, 145))
            p.setFont(QFont("Sans", 9))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Waiting for EAR signal...")
            p.end()
            return

        mx = max(max(self._data), self._threshold * 2.0, 0.42)

        def yp(v: float) -> float:
            return m + ph * (1.0 - max(0.0, min(v, mx)) / max(mx, 0.01))

        def xp(i: int) -> float:
            return m + i * pw / max(self._max - 1, 1)

        # Safe / alert zones
        ty = yp(self._threshold)
        p.fillRect(QRectF(m, ty, pw, h - m - ty), QBrush(QColor(255, 65, 65, 28)))
        p.fillRect(QRectF(m, m, pw, max(0.0, ty - m)), QBrush(QColor(46, 204, 113, 14)))

        # Subtle grid lines
        p.setPen(QPen(QColor(60, 60, 75, 110), 1, Qt.PenStyle.DotLine))
        for frac in (0.25, 0.5, 0.75):
            gy = m + ph * frac
            p.drawLine(int(m), int(gy), int(w - m), int(gy))

        # Threshold line (adaptive curve if available, else flat dashed line)
        off = self._max - len(self._data)
        p.setPen(QPen(QColor(255, 204, 0), 1.2, Qt.PenStyle.DashLine))
        if len(self._thresholds) == len(self._data) and len(self._thresholds) > 1:
            tpath = QPainterPath()
            for i, tv in enumerate(self._thresholds):
                tx, ty_i = xp(off + i), yp(tv)
                tpath.moveTo(tx, ty_i) if i == 0 else tpath.lineTo(tx, ty_i)
            p.drawPath(tpath)
        else:
            p.drawLine(int(m), int(ty), int(w - m), int(ty))

        # EAR curve
        if len(self._data) > 1:
            path = QPainterPath()
            for i, v in enumerate(self._data):
                x, y = xp(off + i), yp(v)
                path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
            line_color = QColor(255, 85, 85) if self._data[-1] < self._threshold else QColor(0, 212, 255)
            p.setPen(QPen(line_color, 2.0))
            p.drawPath(path)

        # Readouts
        p.setFont(QFont("Consolas", 8))
        p.setPen(QColor(235, 235, 245))
        p.drawText(w - m - 90, m + 12, f"EAR {self._data[-1]:.3f}")
        p.setPen(QColor(190, 190, 210))
        p.drawText(m + 4, m + 12, f"PERCLOS {self._perclos * 100:.0f}%")
        p.setPen(QColor(255, 204, 0))
        p.drawText(m + 4, int(max(m + 24, ty - 4)), f"Thr {self._threshold:.3f}")
        p.end()
