from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2

from .audit import AuditWriter
from .calibration import NormalRunCalibrator
from .config import DetectorConfig
from .detector import PieceShiftDetector
from .masks import MaskSpec, parse_polygon, parse_rects
from .pipeline import AdaptiveShiftPipeline
from .stress import PROFILES, apply_stress, get_stress_profile

_FILE_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Detect persistent physical displacement of a 3D-printed part "
            "relative to the print bed."
        )
    )
    parser.add_argument("video", help="Input video path")
    parser.add_argument("--output", default="runs/latest", help="Audit output folder")
    parser.add_argument("--config", help="JSON file overriding detector thresholds")
    parser.add_argument("--roi-file", help="JSON bed ROI / masks file")
    parser.add_argument(
        "--roi",
        help='Bed polygon in source coordinates: "x1,y1;x2,y2;x3,y3;..."',
    )
    parser.add_argument(
        "--ignore-rect",
        action="append",
        default=[],
        help="Repeatable overlay exclusion: x,y,width,height",
    )
    parser.add_argument(
        "--warmup-fps",
        type=float,
        help="Heavy-analysis cadence while acquiring/reacquiring a baseline",
    )
    parser.add_argument(
        "--analysis-fps",
        type=float,
        help="Heavy-analysis cadence while stable (default from config: 8)",
    )
    parser.add_argument(
        "--burst-fps",
        type=float,
        help="Heavy-analysis cadence after gate suspicion (default: 60)",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        help=(
            "Legacy compatibility: set both analysis and burst FPS to this "
            "value. The lightweight gate still observes input frames."
        ),
    )
    parser.add_argument(
        "--start", type=float, default=0.0, help="Start time in seconds"
    )
    parser.add_argument("--end", type=float, help="Optional end time in seconds")
    parser.add_argument(
        "--debug-video",
        action="store_true",
        help="Write the analyzed annotated frame stream",
    )
    parser.add_argument(
        "--json-lines",
        action="store_true",
        help="Print detector and vision-health transitions as JSON lines",
    )
    parser.add_argument(
        "--exit-2-on-confirmed",
        action="store_true",
        help="Return exit code 2 when at least one shift is confirmed",
    )
    parser.add_argument(
        "--calibrate-normal",
        metavar="CONFIG_JSON",
        help=(
            "Treat the selected interval as known-normal footage and write a "
            "compatible calibrated config only if the run is valid."
        ),
    )
    parser.add_argument(
        "--calibration-report",
        help=(
            "Calibration diagnostics JSON path (defaults inside --output "
            "when --calibrate-normal is used)"
        ),
    )
    parser.add_argument(
        "--stress-profile",
        choices=sorted(PROFILES),
        default="none",
        help=(
            "Deterministic acquisition perturbation for qualification only; "
            "never enable this in production."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video_path = Path(args.video)
    if not video_path.exists():
        raise SystemExit(f"Input video not found: {video_path}")
    if args.end is not None and args.end <= args.start:
        raise SystemExit("--end must be greater than --start")

    config_values: dict[str, Any] = {}
    if args.config:
        config_values = json.loads(Path(args.config).read_text(encoding="utf-8"))
    config = DetectorConfig.from_dict(config_values)
    stress_profile = get_stress_profile(args.stress_profile)

    mask_spec = MaskSpec.from_json(args.roi_file) if args.roi_file else MaskSpec()
    if args.roi:
        mask_spec.bed_polygon = parse_polygon(args.roi)
    mask_spec.ignore_rects.extend(parse_rects(args.ignore_rect))

    warmup_fps = args.warmup_fps or config.warmup_fps
    analysis_fps = args.analysis_fps or config.analysis_fps
    burst_fps = args.burst_fps or config.burst_fps
    if args.sample_fps is not None:
        if args.sample_fps <= 0:
            raise SystemExit("--sample-fps must be positive")
        analysis_fps = args.sample_fps
        warmup_fps = args.sample_fps
        burst_fps = args.sample_fps
    if warmup_fps < analysis_fps or warmup_fps > burst_fps:
        raise SystemExit("--warmup-fps must be between analysis and burst FPS")
    if burst_fps < analysis_fps:
        raise SystemExit("--burst-fps cannot be below --analysis-fps")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if source_fps <= 0:
        source_fps = max(burst_fps, analysis_fps)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    input_sha256 = _file_sha256(video_path)
    input_stride = max(1, round(source_fps / max(config.input_fps_cap, 0.1)))
    effective_input_fps = source_fps / input_stride
    capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, args.start) * 1000.0)

    detector = PieceShiftDetector(config=config, mask_spec=mask_spec)
    pipeline = AdaptiveShiftPipeline(
        detector,
        config=config,
        mask_spec=mask_spec,
        warmup_fps=warmup_fps,
        analysis_fps=analysis_fps,
        burst_fps=burst_fps,
    )
    audit = AuditWriter(
        args.output,
        input_path=str(video_path),
        config=config,
        fps=source_fps,
    )
    calibrator = NormalRunCalibrator(config) if args.calibrate_normal else None
    writer = None
    last_frame = 0
    last_time = args.start
    input_counter = 0
    roi_written = False
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            time_seconds = frame_index / source_fps
            if args.end is not None and time_seconds > args.end:
                break
            frame = apply_stress(frame, frame_index, stress_profile)
            input_counter += 1
            if (input_counter - 1) % input_stride:
                continue
            last_frame, last_time = frame_index, time_seconds
            output = pipeline.process(frame, frame_index, time_seconds)
            result = output.detection
            if result is None:
                continue

            if not roi_written:
                roi = detector.roi_mask
                registration = detector.registration_mask
                if roi is not None and registration is not None:
                    audit.write_roi_artifacts(
                        result.current,
                        roi,
                        registration,
                        detector.mask_diagnostics,
                    )
                    roi_written = True
            audit.write_frame(
                result,
                gate=output.gate,
                analysis_mode=output.mode.value,
            )
            if calibrator is not None:
                calibrator.observe(result, output.gate)

            if args.json_lines:
                _print_transitions(result, output)

            if args.debug_video:
                if writer is None:
                    output_path = Path(args.output) / "annotated.mp4"
                    height, width = result.final_overlay.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        min(burst_fps, effective_input_fps),
                        (width, height),
                    )
                writer.write(result.final_overlay)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        pipeline.finish(last_frame, last_time)
        elapsed = max(1e-9, time.perf_counter() - started)
        calibration_report = calibrator.finalize() if calibrator is not None else None
        extra: dict[str, Any] = {
            "source_frame_count": frame_count,
            "source_width": source_width,
            "source_height": source_height,
            "input_sha256": input_sha256,
            "requested_start_seconds": args.start,
            "requested_end_seconds": args.end,
            "requested_interval_complete": (
                args.end is None
                or last_time
                >= args.end - max(2.0 / max(source_fps, 1.0), 0.05)
            ),
            "input_stride": input_stride,
            "effective_input_fps": effective_input_fps,
            "analysis_fps": analysis_fps,
            "warmup_fps": warmup_fps,
            "burst_fps": burst_fps,
            "scene_resets": detector.scene_resets,
            "pipeline": pipeline.stats.to_dict(),
            "processing_wall_seconds": elapsed,
            "input_throughput_fps": pipeline.stats.input_frames / elapsed,
            "analysis_throughput_fps": pipeline.stats.analyzed_frames / elapsed,
            "mask_diagnostics": (
                asdict(detector.mask_diagnostics)
                if detector.mask_diagnostics is not None
                else None
            ),
            "mask_profile_id": mask_spec.profile_id,
            "stress_profile": stress_profile.name,
            "calibration": (
                calibration_report.to_dict() if calibration_report is not None else None
            ),
        }
        audit.close(detector.events, extra=extra)

    calibration_invalid = False
    if calibrator is not None:
        assert calibration_report is not None
        report_path = Path(
            args.calibration_report or (Path(args.output) / "calibration_report.json")
        )
        _atomic_json(report_path, calibration_report.to_dict())
        if calibration_report.valid:
            _atomic_json(
                Path(args.calibrate_normal),
                calibration_report.recommended_config,
            )
        else:
            calibration_invalid = True

    confirmed = [
        event for event in detector.events if event.status == "confirmed_shift"
    ]
    print(
        f"Processed audit in {args.output}: "
        f"{len(confirmed)} confirmed shift(s), "
        f"{len(detector.events) - len(confirmed)} pre-alert-only event(s), "
        f"{pipeline.stats.analyzed_frames}/{pipeline.stats.input_frames} "
        "frames used by heavy analysis."
    )
    if calibration_invalid:
        print(
            "Calibration was not applied; inspect calibration_report.json.",
            file=sys.stderr,
        )
        return 3
    interval_incomplete = bool(
        args.end is not None
        and last_time < args.end - max(2.0 / max(source_fps, 1.0), 0.05)
    )
    if interval_incomplete:
        print(
            "Input ended before the requested interval; audit is incomplete.",
            file=sys.stderr,
        )
        return 4
    return 2 if confirmed and args.exit_2_on_confirmed else 0


def _print_transitions(result: Any, output: Any) -> None:
    if result.transition:
        print(
            json.dumps(
                {
                    "event": result.transition,
                    "frame_index": result.frame_index,
                    "time_seconds": result.time_seconds,
                    "score": result.metrics.score,
                    "displacement_px": result.metrics.displacement_px,
                    "displacement_mm": result.metrics.displacement_mm,
                    "bbox": result.metrics.bbox,
                    "track_id": result.metrics.track_id,
                    "trigger_type": (
                        result.event.trigger_type if result.event is not None else None
                    ),
                    "vision_status": result.vision_health.status.value,
                    "alert_armed": result.alert_armed,
                    "auto_pause_eligible": (result.safety.auto_pause_eligible),
                    "analysis_mode": output.mode.value,
                    "gate_score": output.gate.score,
                    "reason": (
                        result.event.pre_alert_reason
                        if result.event is not None and result.transition == "pre_alert"
                        else result.event.confirmed_reason
                        if result.event is not None
                        and result.transition == "confirmed_shift"
                        and result.event.confirmed_reason is not None
                        else result.event.reason
                        if result.event is not None
                        else result.metrics.reason
                    ),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if result.health_transition:
        print(
            json.dumps(
                {
                    "event": result.health_transition,
                    "frame_index": result.frame_index,
                    "time_seconds": result.time_seconds,
                    "vision_status": result.vision_health.status.value,
                    "vision_quality": result.vision_health.quality,
                    "confirmation_allowed": (result.vision_health.confirmation_allowed),
                    "reason": result.vision_health.reason,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _file_sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    cached = _FILE_HASH_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _FILE_HASH_CACHE[key] = value
    return value


if __name__ == "__main__":
    sys.exit(main())
