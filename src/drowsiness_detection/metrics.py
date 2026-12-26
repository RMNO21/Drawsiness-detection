"""Session telemetry and discrete alert-episode tracking (CSV / JSON export)."""

from __future__ import annotations

import csv
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

from drowsiness_detection.fatigue_engine import DrowsinessLevel


class SessionMetrics:
    """Tracks session KPIs and discrete drowsiness alert episodes.

    Unlike raw frame counters, ``warnings``, ``alarms``, and ``emergencies``
    count **transitions into** each alert level (discrete episodes).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.start = time.perf_counter()
        self.total_frames = 0
        self.face_frames = 0
        self.blinks = 0
        self.yawns = 0
        self.warnings = 0
        self.alarms = 0
        self.emergencies = 0
        self.fps_samples: deque[float] = deque(maxlen=60)
        self.longest_closure = 0.0
        self.peak_perclos = 0.0
        self.peak_score = 0.0
        self._last_level = DrowsinessLevel.NORMAL
        self.alert_events: list[dict[str, Any]] = []

    def update_frame(
        self,
        has_face: bool,
        blink_count: int,
        drowsiness_level: DrowsinessLevel,
        closure_sec: float,
        fps: float,
        yawn_count: int = 0,
        perclos: float = 0.0,
        drowsiness_score: float = 0.0,
        timestamp: float | None = None,
        reasons: list[str] | None = None,
    ) -> None:
        self.total_frames += 1
        if has_face:
            self.face_frames += 1
        if blink_count > self.blinks:
            self.blinks = blink_count
        if yawn_count > self.yawns:
            self.yawns = yawn_count
        if closure_sec > self.longest_closure:
            self.longest_closure = closure_sec
        if perclos > self.peak_perclos:
            self.peak_perclos = perclos
        if drowsiness_score > self.peak_score:
            self.peak_score = drowsiness_score
        if fps > 0.0:
            self.fps_samples.append(fps)

        # Count discrete alert episodes only when transitioning into a higher level
        if drowsiness_level != self._last_level and drowsiness_level > DrowsinessLevel.NORMAL:
            if drowsiness_level > self._last_level:
                if drowsiness_level == DrowsinessLevel.WARNING:
                    self.warnings += 1
                elif drowsiness_level == DrowsinessLevel.ALARM:
                    self.alarms += 1
                elif drowsiness_level == DrowsinessLevel.EMERGENCY:
                    self.emergencies += 1
                self.alert_events.append(
                    {
                        "frame": self.total_frames,
                        "timestamp": round(
                            timestamp if timestamp is not None else time.perf_counter(), 3
                        ),
                        "level": drowsiness_level.name,
                        "closure_sec": round(closure_sec, 3),
                        "perclos": round(perclos, 4),
                        "score": round(drowsiness_score, 1),
                        "reasons": list(reasons or []),
                    }
                )
        self._last_level = drowsiness_level

    def avg_fps(self) -> float:
        if not self.fps_samples:
            return 0.0
        return float(sum(self.fps_samples) / len(self.fps_samples))

    def face_detection_rate(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return float(self.face_frames / self.total_frames)

    def uptime(self) -> str:
        secs = max(0, int(time.perf_counter() - self.start))
        h, rem = divmod(secs, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "uptime": self.uptime(),
            "total_frames": self.total_frames,
            "face_frames": self.face_frames,
            "face_detection_rate": round(self.face_detection_rate(), 4),
            "blinks": self.blinks,
            "yawns": self.yawns,
            "warnings": self.warnings,
            "alarms": self.alarms,
            "emergencies": self.emergencies,
            "avg_fps": round(self.avg_fps(), 2),
            "longest_closure_sec": round(self.longest_closure, 3),
            "peak_perclos": round(self.peak_perclos, 4),
            "peak_score": round(self.peak_score, 1),
            "alert_events": self.alert_events,
        }

    def export_csv(self, path: str | Path = "statistics.csv") -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Metric", "Value"])
            writer.writerow(["Uptime", self.uptime()])
            writer.writerow(["Frames", self.total_frames])
            writer.writerow(["Face detected", self.face_frames])
            writer.writerow(["Face detection rate", f"{self.face_detection_rate() * 100:.1f}%"])
            writer.writerow(["Blinks", self.blinks])
            writer.writerow(["Yawns", self.yawns])
            writer.writerow(["Warning episodes", self.warnings])
            writer.writerow(["Alarm episodes", self.alarms])
            writer.writerow(["Emergency episodes", self.emergencies])
            writer.writerow(["Avg FPS", f"{self.avg_fps():.1f}"])
            writer.writerow(["Longest closure", f"{self.longest_closure:.2f}s"])
            writer.writerow(["Peak PERCLOS", f"{self.peak_perclos * 100:.1f}%"])
            writer.writerow(["Peak fatigue score", f"{self.peak_score:.1f}"])
        return out

    def export_json(self, path: str | Path = "session_report.json") -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out
