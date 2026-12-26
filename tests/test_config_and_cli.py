"""Tests for AppConfig validation/persistence and CLI benchmark execution."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from drowsiness_detection.config import AppConfig


def test_config_validation_and_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig(
        alarm_volume=9.5,
        sensitivity=-0.5,
        drowsiness_warning_sec=2.0,
        drowsiness_alarm_sec=1.0,
        drowsiness_emergency_sec=1.5,
        log_level="invalid",
    )
    assert cfg.alarm_volume == 1.0
    assert cfg.sensitivity == 0.0
    assert cfg.drowsiness_alarm_sec > cfg.drowsiness_warning_sec
    assert cfg.drowsiness_emergency_sec > cfg.drowsiness_alarm_sec
    assert cfg.log_level == "INFO"

    cfg_path = tmp_path / "settings.json"
    cfg.save(cfg_path)
    loaded = AppConfig.load(cfg_path)
    assert loaded.drowsiness_warning_sec == cfg.drowsiness_warning_sec
    assert loaded.log_level == "INFO"


def test_config_corrupt_json_falls_back_gracefully(tmp_path: Path) -> None:
    bad_path = tmp_path / "corrupt.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    loaded = AppConfig.load(bad_path)
    assert loaded == AppConfig()


def test_cli_benchmark_exits_zero(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_json = tmp_path / "bench.json"
    proc = subprocess.run(
        [sys.executable, str(repo_root / "main.py"), "--benchmark", "--json", str(out_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["all_passed"] is True
    assert len(data["scenarios"]) == 6
    assert data["throughput_fps"] > 1000
