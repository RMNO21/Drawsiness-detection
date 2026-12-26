"""Command-line interface, headless video analyzer, and synthetic benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any

from drowsiness_detection.config import AppConfig
from drowsiness_detection.detectors import FaceResult
from drowsiness_detection.fatigue_engine import DrowsinessLevel, FatigueEngine
from drowsiness_detection.logger import setup_logging
from drowsiness_detection.metrics import SessionMetrics

logger = logging.getLogger(__name__)


def _calibrate_engine(engine: FatigueEngine, open_ear: float = 0.30, fps: float = 30.0) -> float:
    """Drive synthetic open-eye frames until calibration completes; returns next timestamp."""
    dt = 1.0 / fps
    ts = 100.0
    total = engine.config.ear_warmup_frames + engine.config.ear_calibration_frames + 2
    for _ in range(total):
        engine.process(
            FaceResult(detected=True, avg_ear=open_ear, left_ear=open_ear, right_ear=open_ear, mar=0.20, confidence=0.98, frame_timestamp=ts),
            fps=fps,
        )
        ts += dt
    return ts


def run_benchmark(json_out: str | Path | None = None) -> int:
    """Run deterministic 6-scenario benchmark verifying FatigueEngine + throughput."""
    fps = 30.0
    dt = 1.0 / fps
    scenarios: list[dict[str, Any]] = []
    total_frames = 0
    total_elapsed = 0.0

    def _run_case(
        name: str,
        frames: list[tuple[float, float, float]],  # (ear, mar, pitch)
        check,
        cfg_override: dict[str, Any] | None = None,
    ) -> None:
        nonlocal total_frames, total_elapsed
        cfg = AppConfig()
        if cfg_override:
            for k, v in cfg_override.items():
                setattr(cfg, k, v)
        cfg.validate()
        engine = FatigueEngine(cfg)
        metrics = SessionMetrics()
        ts = _calibrate_engine(engine, open_ear=0.30, fps=fps)

        max_level = DrowsinessLevel.NORMAL
        last_m = None
        t0 = time.perf_counter()
        for ear, mar, pitch in frames:
            face = FaceResult(
                detected=True,
                avg_ear=ear,
                left_ear=ear,
                right_ear=ear,
                mar=mar,
                head_pitch=pitch,
                confidence=0.97,
                frame_timestamp=ts,
            )
            last_m = engine.process(face, fps=fps)
            metrics.update_frame(
                has_face=True,
                blink_count=last_m.blink_count,
                drowsiness_level=last_m.drowsiness_level,
                closure_sec=last_m.eyes_closed_duration_sec,
                fps=fps,
                yawn_count=last_m.yawn_count,
                perclos=last_m.perclos,
                drowsiness_score=last_m.drowsiness_score,
                timestamp=ts,
                reasons=last_m.alert_reasons,
            )
            if last_m.drowsiness_level > max_level:
                max_level = last_m.drowsiness_level
            ts += dt
        elapsed = time.perf_counter() - t0
        total_frames += len(frames)
        total_elapsed += elapsed

        assert last_m is not None
        passed, detail = check(max_level, last_m, metrics)
        scenarios.append(
            {
                "scenario": name,
                "frames": len(frames),
                "max_level": max_level.name,
                "passed": bool(passed),
                "detail": detail,
                "latency_us": round((elapsed / max(1, len(frames))) * 1e6, 2),
            }
        )

    # 1. Alert baseline (10s steady open eyes)
    _run_case(
        "alert_baseline",
        [(0.30, 0.20, 0.0)] * 300,
        lambda lvl, m, s: (lvl == DrowsinessLevel.NORMAL and m.blink_count == 0, f"max={lvl.name}, blinks={m.blink_count}"),
    )

    # 2. Normal blinks + 1-frame glitch rejection
    blink_seq = [(0.30, 0.20, 0.0)] * 20
    # 1-frame glitch (should NOT count as blink)
    blink_seq += [(0.10, 0.20, 0.0)]
    blink_seq += [(0.30, 0.20, 0.0)] * 20
    # 3 valid blinks (~167ms each = 5 frames at 30 FPS)
    for _ in range(3):
        blink_seq += [(0.10, 0.20, 0.0)] * 5
        blink_seq += [(0.30, 0.20, 0.0)] * 30
    _run_case(
        "blinks_and_glitch_filter",
        blink_seq,
        lambda lvl, m, s: (lvl == DrowsinessLevel.NORMAL and m.blink_count == 3, f"max={lvl.name}, blinks={m.blink_count}/3"),
    )

    # 3. Sustained microsleep escalation (3.0s eyes closed)
    micro_seq = [(0.30, 0.20, 0.0)] * 10 + [(0.10, 0.20, 0.0)] * 95 + [(0.30, 0.20, 0.0)] * 10
    _run_case(
        "microsleep_escalation",
        micro_seq,
        lambda lvl, m, s: (
            lvl == DrowsinessLevel.EMERGENCY and s.warnings >= 1 and s.alarms >= 1 and s.emergencies == 1,
            f"max={lvl.name}, W/A/E={s.warnings}/{s.alarms}/{s.emergencies}",
        ),
    )

    # 4. High PERCLOS (repeated 0.6s closures in rolling window)
    perclos_seq: list[tuple[float, float, float]] = []
    for _ in range(10):
        perclos_seq += [(0.10, 0.20, 0.0)] * 15  # 0.5s closed
        perclos_seq += [(0.30, 0.20, 0.0)] * 30  # 1.0s open (33% PERCLOS)
    _run_case(
        "perclos_fatigue",
        perclos_seq,
        lambda lvl, m, s: (lvl >= DrowsinessLevel.ALARM and s.peak_perclos >= 0.25, f"max={lvl.name}, peak_perclos={s.peak_perclos*100:.1f}%"),
    )

    # 5. Yawning fatigue (3 sustained yawns)
    yawn_seq: list[tuple[float, float, float]] = []
    for _ in range(3):
        yawn_seq += [(0.30, 0.82, 0.0)] * 50  # 1.67s yawn
        yawn_seq += [(0.30, 0.20, 0.0)] * 140  # 4.67s cooldown
    _run_case(
        "yawn_fatigue",
        yawn_seq,
        lambda lvl, m, s: (m.yawn_count == 3 and lvl >= DrowsinessLevel.WARNING, f"max={lvl.name}, yawns={m.yawn_count}/3"),
    )

    # 6. Head-nod microsleep (2.0s downward pitch)
    nod_seq = [(0.30, 0.20, 0.0)] * 10 + [(0.30, 0.20, 30.0)] * 65 + [(0.30, 0.20, 0.0)] * 10
    _run_case(
        "head_nod_microsleep",
        nod_seq,
        lambda lvl, m, s: (lvl >= DrowsinessLevel.ALARM, f"max={lvl.name}, peak_score={s.peak_score:.1f}"),
    )

    throughput = total_frames / max(total_elapsed, 1e-9)
    avg_latency_us = (total_elapsed / max(1, total_frames)) * 1e6
    all_passed = all(s["passed"] for s in scenarios)

    print("\n=== Drowsiness Detection v2.0 Engine Benchmark ===")
    print(f"{'Scenario':<26} {'Frames':>7} {'Max Level':<10} {'Latency':>10} {'Result':<6} Detail")
    print("-" * 92)
    for sc in scenarios:
        tag = "PASS" if sc["passed"] else "FAIL"
        print(
            f"{sc['scenario']:<26} {sc['frames']:>7} {sc['max_level']:<10} "
            f"{sc['latency_us']:>7.1f} µs {tag:<6} {sc['detail']}"
        )
    print("-" * 92)
    print(
        f"Total: {total_frames} frames in {total_elapsed * 1000:.2f} ms | "
        f"Throughput: {throughput:,.0f} FPS | Avg Latency: {avg_latency_us:.1f} µs/frame | "
        f"Status: {'ALL PASSED' if all_passed else 'FAILED'}\n"
    )

    if json_out is not None:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0.0",
            "total_frames": total_frames,
            "total_elapsed_ms": round(total_elapsed * 1000.0, 3),
            "throughput_fps": round(throughput, 1),
            "avg_latency_us": round(avg_latency_us, 2),
            "all_passed": all_passed,
            "scenarios": scenarios,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if all_passed else 1


def run_headless_video(
    video_path: str | Path,
    config: AppConfig,
    output_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> int:
    """Analyze a video file headlessly with optional annotated output and report."""
    import cv2

    from drowsiness_detection.camera import VideoSource
    from drowsiness_detection.detectors import FaceDetector
    from drowsiness_detection.renderer import draw_hud

    detector = FaceDetector(config)
    engine = FatigueEngine(config)
    metrics = SessionMetrics()
    source = VideoSource(config, source=video_path)
    if not source.open():
        detector.close()
        print(f"Error: cannot open video '{video_path}'", file=sys.stderr)
        return 1

    writer = None
    src_fps = source.source_fps
    frame_idx = 0
    try:
        while True:
            frame = source.read()
            if frame is None:
                break
            ts = frame_idx / max(src_fps, 1.0)
            face = detector.detect(frame, timestamp=ts)
            fm = engine.process(face, fps=src_fps)
            metrics.update_frame(
                has_face=face.detected,
                blink_count=fm.blink_count,
                drowsiness_level=fm.drowsiness_level,
                closure_sec=fm.eyes_closed_duration_sec,
                fps=source.current_fps or src_fps,
                yawn_count=fm.yawn_count,
                perclos=fm.perclos,
                drowsiness_score=fm.drowsiness_score,
                timestamp=ts,
                reasons=fm.alert_reasons,
            )

            if output_path is not None:
                vis = draw_hud(
                    frame,
                    face,
                    fm,
                    fps=source.current_fps or src_fps,
                    show_landmarks=config.show_landmarks,
                )
                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(output_path), fourcc, src_fps, (w, h))
                writer.write(vis)
            frame_idx += 1
    finally:
        if writer is not None:
            writer.release()
        source.close()
        detector.close()

    if report_path is not None:
        rp = Path(report_path)
        if rp.suffix.lower() == ".csv":
            metrics.export_csv(rp)
        else:
            metrics.export_json(rp)

    print(json.dumps(metrics.to_dict(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drowsiness-detect",
        description="Real-time multi-modal driver fatigue monitoring system (v2.0.0)",
    )
    parser.add_argument("--config", default="settings.json", help="Path to JSON config file")
    parser.add_argument("--video", help="Analyze a video file headlessly (or pass to GUI with --gui)")
    parser.add_argument("--output", help="Optional path for annotated MP4 output (with --video)")
    parser.add_argument("--report", help="Optional path for JSON/CSV session report (with --video)")
    parser.add_argument("--benchmark", action="store_true", help="Run synthetic 6-scenario engine benchmark")
    parser.add_argument("--json", help="Write benchmark results as JSON (with --benchmark)")
    parser.add_argument("--download-models", action="store_true", help="Download YuNet and dlib landmark models")
    parser.add_argument("--gui", action="store_true", help="Launch PySide6 GUI even when --video is provided")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = AppConfig.load(args.config)

    if args.benchmark:
        return run_benchmark(json_out=args.json)

    setup_logging(config.log_level, config.log_dir)

    if args.download_models:
        from drowsiness_detection.models import download_all_models

        paths = download_all_models(config.models_dir)
        for name, path in paths.items():
            print(f"{name}: {path}")
        return 0

    if args.video and not args.gui:
        return run_headless_video(args.video, config, output_path=args.output, report_path=args.report)

    # Launch GUI mode
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    try:
        from PySide6.QtWidgets import QApplication

        from drowsiness_detection.gui.app import DrowsinessApp
    except ImportError:
        print(
            "PySide6 is not installed. Install GUI dependencies with:\n"
            "  pip install '.[full]'\n"
            "Or run headless modes: --benchmark, --video <file>, --download-models",
            file=sys.stderr,
        )
        return 1

    qapp = QApplication(sys.argv)
    window = DrowsinessApp(config, video_path=args.video)
    window.show()
    return qapp.exec()


if __name__ == "__main__":
    raise SystemExit(main())
