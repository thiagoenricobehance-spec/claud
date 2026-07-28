from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2

from .config import DetectorConfig
from .detector import DetectionResult, EventRecord


FRAME_FIELDS = [
    "frame_index",
    "time_seconds",
    "state",
    "transition",
    "registration_ok",
    "registration_method",
    "registration_error",
    "area_px",
    "area_ratio",
    "displacement_dx",
    "displacement_dy",
    "displacement_px",
    "raw_anchor_motion_px",
    "local_bed_motion_px",
    "mass_displacement_px",
    "anchor_coherence",
    "previous_motion_px",
    "flow_coherence",
    "pair_balance",
    "score",
    "bbox",
    "reason",
]


class AuditWriter:
    def __init__(
        self,
        output_dir: str | Path,
        *,
        input_path: str,
        config: DetectorConfig,
        fps: float,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_dir = self.output_dir / "events"
        self.events_dir.mkdir(exist_ok=True)
        self.frame_csv_path = self.output_dir / "frame_metrics.csv"
        self.event_csv_path = self.output_dir / "events.csv"
        self.summary_path = self.output_dir / "summary.json"
        self.input_path = input_path
        self.config = config
        self.fps = fps
        self.processed_frames = 0
        self.registration_failures = 0
        self._frame_file = self.frame_csv_path.open("w", newline="", encoding="utf-8")
        self._frame_writer = csv.DictWriter(self._frame_file, fieldnames=FRAME_FIELDS)
        self._frame_writer.writeheader()

    def write_frame(self, result: DetectionResult) -> None:
        self.processed_frames += 1
        if not result.registration.ok:
            self.registration_failures += 1
        metrics = result.metrics
        self._frame_writer.writerow(
            {
                "frame_index": result.frame_index,
                "time_seconds": f"{result.time_seconds:.6f}",
                "state": result.state.value,
                "transition": result.transition or "",
                "registration_ok": result.registration.ok,
                "registration_method": result.registration.method,
                "registration_error": f"{result.registration.error:.4f}",
                "area_px": metrics.area_px,
                "area_ratio": f"{metrics.area_ratio:.8f}",
                "displacement_dx": f"{metrics.displacement_dx:.4f}",
                "displacement_dy": f"{metrics.displacement_dy:.4f}",
                "displacement_px": f"{metrics.displacement_px:.4f}",
                "raw_anchor_motion_px": f"{metrics.raw_anchor_motion_px:.4f}",
                "local_bed_motion_px": f"{metrics.local_bed_motion_px:.4f}",
                "mass_displacement_px": f"{metrics.mass_displacement_px:.4f}",
                "anchor_coherence": f"{metrics.anchor_coherence:.4f}",
                "previous_motion_px": f"{metrics.previous_motion_px:.4f}",
                "flow_coherence": f"{metrics.flow_coherence:.4f}",
                "pair_balance": f"{metrics.pair_balance:.4f}",
                "score": f"{metrics.score:.4f}",
                "bbox": json.dumps(metrics.bbox),
                "reason": metrics.reason,
            }
        )
        if result.transition:
            self.save_snapshot(result, result.transition)

    def save_snapshot(self, result: DetectionResult, label: str) -> None:
        event_id = result.event.event_id if result.event else 0
        directory = self.events_dir / f"event_{event_id:04d}" / (
            f"{label}_frame_{result.frame_index:08d}"
        )
        directory.mkdir(parents=True, exist_ok=True)
        images = {
            "current.jpg": result.current,
            "baseline.jpg": result.baseline,
            "previous.jpg": result.previous,
            "diff_overlay.jpg": result.diff_overlay,
            "motion_flow_overlay.jpg": result.flow_overlay,
            "final_bbox_overlay.jpg": result.final_overlay,
            "diff_mask.png": result.diff_mask,
        }
        for name, image in images.items():
            cv2.imwrite(str(directory / name), image)
        payload = {
            "frame_index": result.frame_index,
            "time_seconds": result.time_seconds,
            "state": result.state.value,
            "transition": result.transition,
            "registration": {
                "ok": result.registration.ok,
                "method": result.registration.method,
                "matches": result.registration.matches,
                "inlier_ratio": result.registration.inlier_ratio,
                "error": result.registration.error,
                "homography": result.registration.homography.tolist(),
            },
            "metrics": asdict(result.metrics),
            "event": result.event.to_dict() if result.event else None,
        }
        (directory / "metrics.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def close(self, events: list[EventRecord], extra: dict[str, Any] | None = None) -> None:
        self._frame_file.flush()
        self._frame_file.close()
        event_fields = list(EventRecord.__dataclass_fields__.keys())
        with self.event_csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=event_fields)
            writer.writeheader()
            for event in events:
                writer.writerow(event.to_dict())
        summary = {
            "schema_version": 1,
            "detector": "piece-shift-detector",
            "input": self.input_path,
            "source_fps": self.fps,
            "processed_frames": self.processed_frames,
            "registration_failures": self.registration_failures,
            "events": [event.to_dict() for event in events],
            "confirmed_shift_count": sum(
                event.status == "confirmed_shift" for event in events
            ),
            "pre_alert_only_count": sum(
                event.status == "pre_alert" for event in events
            ),
            "config": self.config.to_dict(),
        }
        if extra:
            summary.update(extra)
        self.summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
