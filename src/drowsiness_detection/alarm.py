"""Progressive audio alarm manager with WAV assets and pre-cached synth fallback."""

from __future__ import annotations

import io
import logging
import math
import struct
import time
import wave
from pathlib import Path
from typing import Any

from drowsiness_detection.config import AppConfig
from drowsiness_detection.fatigue_engine import DrowsinessLevel

logger = logging.getLogger(__name__)

_LEVEL_FILENAMES = {
    DrowsinessLevel.WARNING: "warning.wav",
    DrowsinessLevel.ALARM: "alarm.wav",
    DrowsinessLevel.EMERGENCY: "emergency.wav",
}

_LEVEL_INTERVALS = {
    DrowsinessLevel.WARNING: 2.0,
    DrowsinessLevel.ALARM: 1.0,
    DrowsinessLevel.EMERGENCY: 0.5,
}

_SYNTH_SPECS = {
    DrowsinessLevel.WARNING: (620.0, 220, 0.35),
    DrowsinessLevel.ALARM: (860.0, 420, 0.60),
    DrowsinessLevel.EMERGENCY: (1080.0, 750, 0.85),
}


def _synthesize_wav_bytes(freq: float, duration_ms: int, amplitude: float, sample_rate: int = 44100) -> bytes:
    """Synthesize a clean harmonic alert tone with fade-in/out envelope."""
    n = max(1, int(sample_rate * duration_ms / 1000))
    fade = min(n // 8, 400)
    samples = []
    for i in range(n):
        env = 1.0
        if fade > 0:
            if i < fade:
                env = i / fade
            elif i > n - fade:
                env = (n - i) / fade
        t = i / sample_rate
        sig = 0.75 * math.sin(2.0 * math.pi * freq * t) + 0.25 * math.sin(
            2.0 * math.pi * freq * 1.5 * t
        )
        samples.append(int(max(-1.0, min(1.0, sig * env * amplitude)) * 32767))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class AlarmManager:
    """Manages progressive WARNING / ALARM / EMERGENCY audio playback safely."""

    def __init__(self, config: AppConfig) -> None:
        self._volume = max(0.0, min(1.0, float(config.alarm_volume)))
        self._sounds_dir = Path(config.sounds_dir)
        self._muted = False
        self._level = DrowsinessLevel.NORMAL
        self._last_alarm = 0.0
        self._alarm_count = 0
        self._pygame: Any = None
        self._sounds: dict[DrowsinessLevel, Any] = {}
        self._avail = False

        try:
            import pygame

            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            self._pygame = pygame
            self._avail = True
            self._preload_sounds()
        except Exception as exc:
            logger.info("Audio backend unavailable (headless mode): %s", exc)
            self._avail = False

    def _resolve_sounds_dir(self) -> Path | None:
        candidates = [
            self._sounds_dir,
            Path(__file__).resolve().parents[2] / "assets" / "sounds",
            Path.cwd() / "assets" / "sounds",
        ]
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        return None

    def _preload_sounds(self) -> None:
        if not self._avail or self._pygame is None:
            return
        resolved = self._resolve_sounds_dir()
        for level, filename in _LEVEL_FILENAMES.items():
            sound = None
            if resolved is not None:
                wav_path = resolved / filename
                if wav_path.is_file():
                    try:
                        sound = self._pygame.mixer.Sound(str(wav_path))
                    except Exception as exc:
                        logger.warning("Failed to load %s: %s", wav_path, exc)
            if sound is None:
                freq, dur, amp = _SYNTH_SPECS[level]
                wav_bytes = _synthesize_wav_bytes(freq, dur, amp)
                sound = self._pygame.mixer.Sound(io.BytesIO(wav_bytes))
            self._sounds[level] = sound

    @property
    def level(self) -> DrowsinessLevel:
        return self._level

    @property
    def alarm_count(self) -> int:
        return self._alarm_count

    @property
    def volume(self) -> float:
        return self._volume

    @volume.setter
    def volume(self, value: float) -> None:
        self._volume = max(0.0, min(1.0, float(value)))

    @property
    def is_muted(self) -> bool:
        return self._muted

    def mute(self) -> None:
        self._muted = True
        self._stop()

    def unmute(self) -> None:
        self._muted = False

    def toggle_mute(self) -> bool:
        if self._muted:
            self.unmute()
        else:
            self.mute()
        return self._muted

    def update(self, level: DrowsinessLevel) -> bool:
        """Update alarm state. Returns ``True`` if an alert sound was triggered."""
        if level == DrowsinessLevel.NORMAL:
            if self._level != DrowsinessLevel.NORMAL:
                self._stop()
            self._level = DrowsinessLevel.NORMAL
            return False

        if self._muted:
            self._stop()
            self._level = level
            return False

        now = time.perf_counter()
        is_escalation = level > self._level
        min_interval = _LEVEL_INTERVALS.get(level, 1.5)

        if not is_escalation and (now - self._last_alarm) < min_interval:
            return False

        self._level = level
        self._last_alarm = now
        self._alarm_count += 1

        if not self._avail or self._pygame is None:
            return True

        sound = self._sounds.get(level)
        if sound is None:
            return False
        try:
            sound.set_volume(self._volume)
            sound.play()
            return True
        except Exception as exc:
            logger.warning("Alarm playback error: %s", exc)
            return False

    def _stop(self) -> None:
        if self._avail and self._pygame is not None:
            try:
                self._pygame.mixer.stop()
            except Exception:
                pass

    def close(self) -> None:
        self._stop()
        self._level = DrowsinessLevel.NORMAL
