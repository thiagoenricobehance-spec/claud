from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from .audit import AuditWriter
from .config import DetectorConfig
from .detector import PieceShiftDetector
from .masks import MaskSpec, parse_polygon, parse_rects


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
    parser.add_argument("--roi-file", help="JSON bed ROI / ignore-region file")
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
        "--sample-fps",
        type=float,
        default=10.0,
        help="Temporal processing rate (default: 10)",
    )
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument("--end", type=float, help="Optional end time in seconds")
    parser.add_argument(
        "--debug-video",
        action="store_true",
        help="Write the final annotated frame stream",
    )
    parser.add_argument(
        "--json-lines",
        action="store_true",
        help="Print state transitions as JSON lines for app integration",
    )
    parser.add_argument(
        "--exit-2-on-confirmed",
        action="store_true",
        help="Return exit code 2 when at least one shift is confirmed",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video_path = Path(args.video)
    if not video_path.exists():
        raise SystemExit(f"Input video not found: {video_path}")

    config_values = {}
    if args.config:
        config_values = json.loads(Path(args.config).read_text(encoding="utf-8"))
    config = DetectorConfig.from_dict(config_values)

    mask_spec = MaskSpec.from_json(args.roi_file) if args.roi_file else MaskSpec()
    if args.roi:
        mask_spec.bed_polygon = parse_polygon(args.roi)
    mask_spec.ignore_rects.extend(parse_rects(args.ignore_rect))

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if source_fps <= 0:
        source_fps = args.sample_fps
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, round(source_fps / max(args.sample_fps, 0.1)))
    capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, args.start) * 1000.0)

    detector = PieceShiftDetector(config=config, mask_spec=mask_spec)
    audit = AuditWriter(
        args.output,
        input_path=str(video_path),
        config=config,
        fps=source_fps,
    )
    writer = None
    last_frame = 0
    last_time = args.start

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            if frame_index % stride:
                continue
            time_seconds = frame_index / source_fps
            if args.end is not None and time_seconds > args.end:
                break
            result = detector.process(frame, frame_index, time_seconds)
            last_frame, last_time = frame_index, time_seconds
            if result is None:
                continue
            audit.write_frame(result)

            if args.json_lines and result.transition:
                print(
                    json.dumps(
                        {
                            "event": result.transition,
                            "frame_index": result.frame_index,
                            "time_seconds": result.time_seconds,
                            "score": result.metrics.score,
                            "displacement_px": result.metrics.displacement_px,
                            "bbox": result.metrics.bbox,
                            "reason": result.metrics.reason,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

            if args.debug_video:
                if writer is None:
                    output_path = Path(args.output) / "annotated.mp4"
                    height, width = result.final_overlay.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        min(args.sample_fps, source_fps),
                        (width, height),
                    )
                writer.write(result.final_overlay)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        detector.finish(last_frame, last_time)
        audit.close(
            detector.events,
            extra={
                "source_frame_count": frame_count,
                "sample_stride": stride,
                "sample_fps_requested": args.sample_fps,
                "scene_resets": detector.scene_resets,
            },
        )

    confirmed = [event for event in detector.events if event.status == "confirmed_shift"]
    print(
        f"Processed audit in {args.output}: "
        f"{len(confirmed)} confirmed shift(s), "
        f"{len(detector.events) - len(confirmed)} pre-alert-only event(s)."
    )
    return 2 if confirmed and args.exit_2_on_confirmed else 0


if __name__ == "__main__":
    sys.exit(main())
