"""Modern dark-theme PySide6 desktop dashboard for Driver Fatigue Monitoring."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
from PySide6.QtCore import QSize, Qt, QTimer, Slot
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from drowsiness_detection.alarm import AlarmManager
from drowsiness_detection.camera import VideoSource
from drowsiness_detection.config import AppConfig
from drowsiness_detection.detectors import FaceDetector, FaceResult
from drowsiness_detection.fatigue_engine import DrowsinessLevel, FatigueEngine
from drowsiness_detection.gui.ear_graph import EARGraphWidget
from drowsiness_detection.metrics import SessionMetrics
from drowsiness_detection.renderer import draw_hud

logger = logging.getLogger(__name__)

# RGB hex colors (fixed BGR->RGB bug from v1.0)
_STATE_HEX = {
    "OPEN": "#2ecc71",
    "CLOSING": "#f39c12",
    "CLOSED": "#ff4444",
    "OPENING": "#00d4ff",
    "CALIBRATING": "#00c8ff",
    "UNKNOWN": "#8a8a9e",
}

_LEVEL_HEX = {
    DrowsinessLevel.NORMAL: "#2ecc71",
    DrowsinessLevel.WARNING: "#ffcc00",
    DrowsinessLevel.ALARM: "#ff8800",
    DrowsinessLevel.EMERGENCY: "#ff3333",
}


class DrowsinessApp(QMainWindow):
    """Main desktop dashboard window."""

    def __init__(self, config: AppConfig, video_path: str | Path | None = None) -> None:
        super().__init__()
        self.config = config
        self._initial_video = video_path
        self._running = False
        self._paused = False
        self._camera: VideoSource | None = None
        self._face_detector: FaceDetector | None = None
        self._engine: FatigueEngine | None = None
        self._alarm = AlarmManager(config)
        self._stats = SessionMetrics()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._process_frame)
        self._video_target = QSize(640, 480)

        self.setWindowTitle("Driver Drowsiness Detection System v2.0")
        self.setMinimumSize(1060, 720)
        self.resize(1260, 780)
        self.setStyleSheet(
            "QMainWindow { background: #141418; color: #eaeaf2; }"
            "QGroupBox { font-weight: bold; color: #cfd3e6; border: 1px solid #2b2b36; "
            "border-radius: 6px; margin-top: 8px; padding-top: 8px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
            "QPushButton { background: #262632; color: #eaeaf2; border: 1px solid #3a3a4a; "
            "border-radius: 5px; padding: 6px 12px; font-weight: bold; }"
            "QPushButton:hover { background: #323244; }"
            "QPushButton:disabled { color: #666; background: #1d1d24; }"
        )
        self._build_ui()
        self._bind_shortcuts()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)

        # Left pane: video + controls
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(8)

        self._video = QLabel("Press Start (F5) or Open Video (Ctrl+O)")
        self._video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video.setMinimumSize(640, 480)
        self._video.setStyleSheet(
            "background: #1a1a22; border-radius: 8px; color: #8a8a9e; font-size: 14px;"
        )
        ll.addWidget(self._video, stretch=1)

        ctrl = QHBoxLayout()
        self._start_btn = QPushButton("Start (F5)")
        self._start_btn.clicked.connect(lambda: self._on_start(self._initial_video))
        self._open_btn = QPushButton("Open Video (Ctrl+O)")
        self._open_btn.clicked.connect(self._on_open_video)
        self._stop_btn = QPushButton("Stop (F6)")
        self._stop_btn.clicked.connect(self._on_stop)
        self._stop_btn.setEnabled(False)
        self._pause_btn = QPushButton("Pause (F7)")
        self._pause_btn.clicked.connect(self._on_pause)
        self._pause_btn.setEnabled(False)
        self._recal_btn = QPushButton("Recalibrate (R)")
        self._recal_btn.clicked.connect(self._on_recalibrate)
        self._recal_btn.setEnabled(False)
        self._export_btn = QPushButton("Export (Ctrl+E)")
        self._export_btn.clicked.connect(self._on_export)
        for btn in (
            self._start_btn,
            self._open_btn,
            self._stop_btn,
            self._pause_btn,
            self._recal_btn,
            self._export_btn,
        ):
            btn.setMinimumHeight(34)
            ctrl.addWidget(btn)
        ll.addLayout(ctrl)

        # Right pane: status, telemetry, chart, controls
        right = QWidget()
        right.setMinimumWidth(330)
        right.setMaximumWidth(370)
        rl = QVBoxLayout(right)
        rl.setSpacing(6)

        # Status box
        sg = QGroupBox("Status")
        sl = QGridLayout(sg)
        self._face_ind = QLabel("No Face")
        self._face_ind.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._face_ind.setMinimumHeight(28)
        self._face_ind.setStyleSheet(
            "background:#24242e; border-radius:4px; color:#888; font-weight:bold;"
        )
        sl.addWidget(self._face_ind, 0, 0)

        self._state_lbl = QLabel("IDLE")
        self._state_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._state_lbl.setMinimumHeight(28)
        self._state_lbl.setStyleSheet(
            "background:#24242e; border-radius:4px; color:#8a8a9e; font-weight:bold;"
        )
        sl.addWidget(self._state_lbl, 0, 1)

        self._status_lbl = QLabel("Ready")
        self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_lbl.setMinimumHeight(36)
        self._status_lbl.setStyleSheet(
            "font-size:15px; font-weight:bold; background:#24242e; border-radius:4px; color:#aaa;"
        )
        sl.addWidget(self._status_lbl, 1, 0, 1, 2)

        self._reason_lbl = QLabel("")
        self._reason_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._reason_lbl.setStyleSheet("color:#b0b5cc; font-size:11px;")
        sl.addWidget(self._reason_lbl, 2, 0, 1, 2)

        self._cal_bar = QProgressBar()
        self._cal_bar.setRange(0, 100)
        self._cal_bar.setValue(0)
        self._cal_bar.setFormat("Calibration: %p%")
        self._cal_bar.setTextVisible(True)
        self._cal_bar.setMaximumHeight(16)
        sl.addWidget(self._cal_bar, 3, 0, 1, 2)
        rl.addWidget(sg)

        # Telemetry metrics grid
        mg = QGroupBox("Telemetry")
        ml = QGridLayout(mg)
        ml.setSpacing(4)
        self._metrics: dict[str, QLabel] = {}
        defs = [
            ("FPS", "0.0"), ("EAR", "0.000"),
            ("Threshold", "0.000"), ("Velocity", "+0.000"),
            ("PERCLOS", "0%"), ("Score", "0.0"),
            ("MAR", "0.00"), ("Yawns", "0"),
            ("Blinks", "0"), ("Blink/m", "0.0"),
            ("Closure", "0.0s"), ("Level", "NORMAL"),
            ("Pitch/Yaw", "0° / 0°"), ("Uptime", "00:00:00"),
        ]
        for i, (name, init) in enumerate(defs):
            row, col = divmod(i, 2)
            card = QFrame()
            card.setMinimumHeight(40)
            card.setStyleSheet("QFrame { background:#22222c; border-radius:5px; }")
            fl = QVBoxLayout(card)
            fl.setContentsMargins(8, 3, 8, 3)
            fl.setSpacing(0)
            nl = QLabel(name)
            nl.setStyleSheet("color:#8d92aa; font-size:10px; background:transparent;")
            vl = QLabel(init)
            vl.setStyleSheet("color:#f2f3f8; font-size:13px; font-weight:bold; background:transparent;")
            fl.addWidget(nl)
            fl.addWidget(vl)
            self._metrics[name] = vl
            ml.addWidget(card, row, col)
        rl.addWidget(mg)

        # EAR graph
        self._graph = EARGraphWidget(history_length=self.config.graph_history_length)
        self._graph.setMinimumHeight(125)
        rl.addWidget(self._graph)

        # Sensitivity slider
        sens_box = QGroupBox("Sensitivity")
        sens_l = QHBoxLayout(sens_box)
        sens_l.addWidget(QLabel("Low"))
        self._sens_slider = QSlider(Qt.Orientation.Horizontal)
        self._sens_slider.setRange(0, 100)
        self._sens_slider.setValue(int(self.config.sensitivity * 100))
        self._sens_slider.valueChanged.connect(self._on_sensitivity)
        sens_l.addWidget(self._sens_slider)
        sens_l.addWidget(QLabel("High"))
        self._sens_lbl = QLabel(f"{int(self.config.sensitivity * 100)}%")
        self._sens_lbl.setStyleSheet("color:#00d4ff; font-weight:bold; min-width:36px;")
        sens_l.addWidget(self._sens_lbl)
        rl.addWidget(sens_box)

        # Volume & mute
        vol_box = QGroupBox("Audio Alert")
        vol_l = QHBoxLayout(vol_box)
        self._mute_btn = QPushButton("Mute (M)")
        self._mute_btn.setCheckable(True)
        self._mute_btn.clicked.connect(self._on_toggle_mute)
        vol_l.addWidget(self._mute_btn)
        self._vol_slider = QSlider(Qt.Orientation.Horizontal)
        self._vol_slider.setRange(0, 100)
        self._vol_slider.setValue(int(self.config.alarm_volume * 100))
        self._vol_slider.valueChanged.connect(lambda v: setattr(self._alarm, "volume", v / 100.0))
        vol_l.addWidget(self._vol_slider)
        rl.addWidget(vol_box)

        rl.addStretch()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        outer.addWidget(splitter)

        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("F5"), self, activated=lambda: self._on_start(self._initial_video))
        QShortcut(QKeySequence("F6"), self, activated=self._on_stop)
        QShortcut(QKeySequence("F7"), self, activated=self._on_pause)
        QShortcut(QKeySequence("M"), self, activated=self._on_toggle_mute)
        QShortcut(QKeySequence("R"), self, activated=self._on_recalibrate)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._on_open_video)
        QShortcut(QKeySequence("Ctrl+E"), self, activated=self._on_export)

    def _on_sensitivity(self, value: int) -> None:
        self._sens_lbl.setText(f"{value}%")
        self.config.sensitivity = value / 100.0
        if self._engine is not None:
            self._engine.set_sensitivity(value / 100.0)

    def _on_toggle_mute(self) -> None:
        muted = self._alarm.toggle_mute()
        self._mute_btn.setChecked(muted)
        self._mute_btn.setText("Unmute (M)" if muted else "Mute (M)")

    def _on_recalibrate(self) -> None:
        if self._engine is not None:
            self._engine.recalibrate()
            self._status_bar.showMessage("Recalibrating baseline EAR...")

    def _on_open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video File",
            "",
            "Video Files (*.mp4 *.avi *.mkv *.mov *.webm);;All Files (*)",
        )
        if not path:
            return
        if self._running:
            self._on_stop()
        self._initial_video = path
        self._on_start(path)

    def _on_export(self) -> None:
        path, selected = QFileDialog.getSaveFileName(
            self,
            "Export Session Report",
            "session_report.json",
            "JSON Report (*.json);;CSV Summary (*.csv)",
        )
        if not path:
            return
        if path.lower().endswith(".csv") or "CSV" in selected:
            out = self._stats.export_csv(path)
        else:
            out = self._stats.export_json(path)
        self._status_bar.showMessage(f"Exported report to {out}")

    def _on_start(self, source: str | Path | None = None) -> None:
        if self._running:
            return
        try:
            self._face_detector = FaceDetector(self.config)
        except Exception as exc:
            QMessageBox.critical(self, "Detector Initialization Error", str(exc))
            return

        self._engine = FatigueEngine(self.config)
        self._camera = VideoSource(self.config, source=source)
        if not self._camera.open():
            QMessageBox.warning(self, "Video Source Error", f"Cannot open source: {source or self.config.camera_index}")
            self._face_detector.close()
            self._face_detector = None
            return

        self._running = True
        self._paused = False
        self._stats.reset()
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._pause_btn.setEnabled(True)
        self._recal_btn.setEnabled(True)
        interval = max(1, int(1000 / self.config.target_fps))
        self._timer.start(interval)
        self._status_bar.showMessage("Monitoring active")

    def _on_stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._timer.stop()
        if self._camera is not None:
            self._camera.close()
            self._camera = None
        self._alarm.close()
        if self._face_detector is not None:
            self._face_detector.close()
            self._face_detector = None
        self._engine = None
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._pause_btn.setEnabled(False)
        self._recal_btn.setEnabled(False)
        self._video.clear()
        self._video.setText("Detection stopped")
        self._status_bar.showMessage("Stopped")

    def _on_pause(self) -> None:
        if not self._running:
            return
        self._paused = not self._paused
        self._pause_btn.setText("Resume (F7)" if self._paused else "Pause (F7)")

    @Slot()
    def _process_frame(self) -> None:
        if not self._running or self._paused or self._camera is None or self._face_detector is None or self._engine is None:
            return

        ts = time.perf_counter()
        frame = self._camera.read()
        if frame is None:
            if self._camera.is_file:
                self._status_bar.showMessage("Video finished")
                self._on_stop()
            return

        h, w = frame.shape[:2]
        if w > 640 or h > 480:
            frame = cv2.resize(frame, (640, 480))

        try:
            face = self._face_detector.detect(frame, ts)
        except Exception as exc:
            logger.warning("Detection error: %s", exc)
            face = FaceResult(frame_timestamp=ts)

        metrics = self._engine.process(face, self._camera.current_fps)
        self._stats.update_frame(
            has_face=face.detected,
            blink_count=metrics.blink_count,
            drowsiness_level=metrics.drowsiness_level,
            closure_sec=metrics.eyes_closed_duration_sec,
            fps=self._camera.current_fps,
            yawn_count=metrics.yawn_count,
            perclos=metrics.perclos,
            drowsiness_score=metrics.drowsiness_score,
            timestamp=ts,
            reasons=metrics.alert_reasons,
        )
        self._alarm.update(metrics.drowsiness_level)

        vis = draw_hud(
            frame,
            face,
            metrics,
            fps=self._camera.current_fps,
            show_landmarks=self.config.show_landmarks,
        )
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
        label_size = self._video.size()
        if label_size != self._video_target:
            self._video_target = label_size
        self._video.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                self._video_target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

        # Update telemetry cards
        self._set_metric("FPS", f"{self._camera.current_fps:.1f}")
        ear_color = "#2ecc71" if metrics.smoothed_ear >= metrics.threshold else "#ff4444"
        self._set_metric("EAR", f"{metrics.smoothed_ear:.3f}", ear_color)
        self._set_metric("Threshold", f"{metrics.threshold:.3f}")
        vel_color = "#ff5555" if metrics.ear_velocity < -0.5 else ("#2ecc71" if metrics.ear_velocity > 0.5 else "#aaa")
        self._set_metric("Velocity", f"{metrics.ear_velocity:+.3f}", vel_color)
        p_color = "#ff4444" if metrics.perclos >= 0.25 else ("#ffcc00" if metrics.perclos >= 0.15 else "#2ecc71")
        self._set_metric("PERCLOS", f"{metrics.perclos * 100:.0f}%", p_color)
        self._set_metric("Score", f"{metrics.drowsiness_score:.1f}", _LEVEL_HEX[metrics.drowsiness_level])
        self._set_metric("MAR", f"{metrics.mar:.2f}", "#ff88d1" if metrics.is_yawning else "#f2f3f8")
        self._set_metric("Yawns", str(metrics.yawn_count))
        self._set_metric("Blinks", str(metrics.blink_count))
        self._set_metric("Blink/m", f"{metrics.blink_rate:.1f}")
        self._set_metric("Closure", f"{metrics.eyes_closed_duration_sec:.1f}s")
        self._set_metric("Level", metrics.drowsiness_level.name, _LEVEL_HEX[metrics.drowsiness_level])
        self._set_metric("Pitch/Yaw", f"{metrics.head_pitch:.0f}° / {metrics.head_yaw:.0f}°")
        self._set_metric("Uptime", self._stats.uptime())

        self._cal_bar.setValue(int(metrics.calibration_progress * 100))
        self._cal_bar.setFormat("Calibrated" if metrics.calibration_done else "Calibration: %p%")

        self._face_ind.setText("Face OK" if face.detected else "No Face")
        self._face_ind.setStyleSheet(
            f"background:{'#0f3b22' if face.detected else '#24242e'}; "
            f"border-radius:4px; color:{'#2ecc71' if face.detected else '#888'}; font-weight:bold;"
        )

        st_color = _STATE_HEX.get(metrics.state_machine_state, "#8a8a9e")
        self._state_lbl.setText(metrics.state_machine_state)
        self._state_lbl.setStyleSheet(
            f"background:#24242e; border-radius:4px; color:{st_color}; font-weight:bold;"
        )

        lvl = metrics.drowsiness_level
        if lvl == DrowsinessLevel.EMERGENCY:
            self._status_lbl.setText("WAKE UP!")
            bg = "#3e1010"
        elif lvl == DrowsinessLevel.ALARM:
            self._status_lbl.setText("ALARM — Eyes Closed")
            bg = "#3d240b"
        elif lvl == DrowsinessLevel.WARNING:
            self._status_lbl.setText("WARNING — Fatigue Detected")
            bg = "#3a320c"
        elif not face.detected:
            self._status_lbl.setText("No Face Detected")
            bg = "#24242e"
        else:
            self._status_lbl.setText("Monitoring")
            bg = "#0f2d1b"
        self._status_lbl.setStyleSheet(
            f"font-size:15px; font-weight:bold; background:{bg}; border-radius:4px; color:{_LEVEL_HEX[lvl]};"
        )
        self._reason_lbl.setText(" • ".join(metrics.alert_reasons))

        self._graph.update_data(
            self._engine.ear_history,
            metrics.threshold,
            self._engine.threshold_history,
            perclos=metrics.perclos,
        )

    def _set_metric(self, name: str, value: str, color: str = "#f2f3f8") -> None:
        lbl = self._metrics.get(name)
        if lbl is None:
            return
        if lbl.text() != value:
            lbl.setText(value)
        style = f"color:{color}; font-size:13px; font-weight:bold; background:transparent;"
        if lbl.styleSheet() != style:
            lbl.setStyleSheet(style)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._on_stop()
        if self._stats.total_frames > 0:
            self._stats.export_csv("statistics.csv")
        event.accept()
