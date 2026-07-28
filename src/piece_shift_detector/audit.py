from __future__ import annotations

import csv
import hashlib
import json
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from . import __version__
from .config import DetectorConfig
from .detector import DetectionResult, EventRecord
from .masks import MaskDiagnostics

if TYPE_CHECKING:
    from .pipeline import GateMetrics


FRAME_FIELDS = [
    "frame_index",
    "time_seconds",
    "state",
    "transition",
    "health_transition",
    "vision_status",
    "vision_quality",
    "vision_reason",
    "confirmation_allowed",
    "alert_armed",
    "registration_ok",
    "registration_method",
    "registration_error",
    "registration_quality",
    "registration_matches",
    "registration_inlier_ratio",
    "registration_phase_response",
    "registration_patch_count",
    "registration_patch_valid_count",
    "registration_patch_consensus",
    "registration_patch_error_p90",
    "frame_quality_ok",
    "frame_quality_score",
    "frame_laplacian_variance",
    "frame_contrast_std",
    "frame_brightness_median",
    "frame_dark_ratio",
    "frame_bright_ratio",
    "frame_illumination_delta",
    "frame_chroma_delta",
    "frame_duplicate_mean_delta",
    "analysis_mode",
    "gate_suspect",
    "gate_strong",
    "gate_score",
    "gate_threshold",
    "gate_changed_ratio",
    "area_px",
    "area_ratio",
    "displacement_dx",
    "displacement_dy",
    "displacement_px",
    "displacement_mm",
    "raw_anchor_motion_px",
    "local_bed_motion_px",
    "mass_displacement_px",
    "anchor_coherence",
    "previous_motion_px",
    "flow_coherence",
    "pair_balance",
    "solidity",
    "extent",
    "edge_density",
    "laplacian_mean",
    "filamentarity",
    "seed_change_ratio",
    "contact_loss_score",
    "rigid_rotation_deg",
    "rigid_scale",
    "rigid_inlier_ratio",
    "rigid_reprojection_error",
    "rigid_points",
    "part_seed_index",
    "track_id",
    "track_age_frames",
    "track_continuity",
    "score",
    "auto_pause_eligible",
    "auto_pause_evidence_frames",
    "auto_pause_blockers",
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
        self.started_at = datetime.now(timezone.utc)
        self.processed_frames = 0
        self.registration_failures = 0
        self.vision_degraded_frames = 0
        self.auto_pause_eligible_frames = 0
        self.monitoring_frames = 0
        self.monitoring_unavailable_frames = 0
        self._monitoring_started = False
        self._roi_written = False
        self._context: deque[tuple[int, float, np.ndarray]] = deque(
            maxlen=self.config.audit_pre_event_frames
        )
        self._frame_file = self.frame_csv_path.open("w", newline="", encoding="utf-8")
        self._frame_writer = csv.DictWriter(self._frame_file, fieldnames=FRAME_FIELDS)
        self._frame_writer.writeheader()

    def write_frame(
        self,
        result: DetectionResult,
        *,
        gate: GateMetrics | None = None,
        analysis_mode: str | None = None,
    ) -> None:
        self.processed_frames += 1
        if not result.registration.ok:
            self.registration_failures += 1
        if result.vision_health.status.value != "healthy":
            self.vision_degraded_frames += 1
        if result.safety.auto_pause_eligible:
            self.auto_pause_eligible_frames += 1
        if result.alert_armed:
            self._monitoring_started = True
        if self._monitoring_started:
            self.monitoring_frames += 1
            if not result.vision_health.confirmation_allowed:
                self.monitoring_unavailable_frames += 1
        metrics = result.metrics
        self._frame_writer.writerow(
            {
                "frame_index": result.frame_index,
                "time_seconds": f"{result.time_seconds:.6f}",
                "state": result.state.value,
                "transition": result.transition or "",
                "health_transition": result.health_transition or "",
                "vision_status": result.vision_health.status.value,
                "vision_quality": f"{result.vision_health.quality:.4f}",
                "vision_reason": result.vision_health.reason,
                "confirmation_allowed": (result.vision_health.confirmation_allowed),
                "alert_armed": result.alert_armed,
                "registration_ok": result.registration.ok,
                "registration_method": result.registration.method,
                "registration_error": f"{result.registration.error:.4f}",
                "registration_quality": f"{result.registration.quality:.4f}",
                "registration_matches": result.registration.matches,
                "registration_inlier_ratio": (
                    f"{result.registration.inlier_ratio:.4f}"
                ),
                "registration_phase_response": (
                    f"{result.registration.phase_response:.4f}"
                ),
                "registration_patch_count": result.registration.patch_count,
                "registration_patch_valid_count": (
                    result.registration.patch_valid_count
                ),
                "registration_patch_consensus": (
                    f"{result.registration.patch_consensus:.4f}"
                ),
                "registration_patch_error_p90": (
                    f"{result.registration.patch_error_p90:.4f}"
                ),
                "frame_quality_ok": result.frame_quality.ok,
                "frame_quality_score": f"{result.frame_quality.score:.4f}",
                "frame_laplacian_variance": (
                    f"{result.frame_quality.laplacian_variance:.4f}"
                ),
                "frame_contrast_std": (
                    f"{result.frame_quality.contrast_std:.4f}"
                ),
                "frame_brightness_median": (
                    f"{result.frame_quality.brightness_median:.4f}"
                ),
                "frame_dark_ratio": f"{result.frame_quality.dark_ratio:.6f}",
                "frame_bright_ratio": f"{result.frame_quality.bright_ratio:.6f}",
                "frame_illumination_delta": (
                    f"{result.frame_quality.illumination_delta:.4f}"
                ),
                "frame_chroma_delta": (
                    f"{result.frame_quality.chroma_delta:.4f}"
                ),
                "frame_duplicate_mean_delta": (
                    f"{result.frame_quality.duplicate_mean_delta:.4f}"
                ),
                "analysis_mode": analysis_mode or "",
                "gate_suspect": gate.suspect if gate else "",
                "gate_strong": gate.strong if gate else "",
                "gate_score": f"{gate.score:.4f}" if gate else "",
                "gate_threshold": f"{gate.threshold:.4f}" if gate else "",
                "gate_changed_ratio": (f"{gate.changed_ratio:.8f}" if gate else ""),
                "area_px": metrics.area_px,
                "area_ratio": f"{metrics.area_ratio:.8f}",
                "displacement_dx": f"{metrics.displacement_dx:.4f}",
                "displacement_dy": f"{metrics.displacement_dy:.4f}",
                "displacement_px": f"{metrics.displacement_px:.4f}",
                "displacement_mm": (
                    f"{metrics.displacement_mm:.4f}"
                    if metrics.displacement_mm is not None
                    else ""
                ),
                "raw_anchor_motion_px": (f"{metrics.raw_anchor_motion_px:.4f}"),
                "local_bed_motion_px": (f"{metrics.local_bed_motion_px:.4f}"),
                "mass_displacement_px": (f"{metrics.mass_displacement_px:.4f}"),
                "anchor_coherence": f"{metrics.anchor_coherence:.4f}",
                "previous_motion_px": (f"{metrics.previous_motion_px:.4f}"),
                "flow_coherence": f"{metrics.flow_coherence:.4f}",
                "pair_balance": f"{metrics.pair_balance:.4f}",
                "solidity": f"{metrics.solidity:.4f}",
                "extent": f"{metrics.extent:.4f}",
                "edge_density": f"{metrics.edge_density:.4f}",
                "laplacian_mean": f"{metrics.laplacian_mean:.4f}",
                "filamentarity": f"{metrics.filamentarity:.4f}",
                "seed_change_ratio": f"{metrics.seed_change_ratio:.6f}",
                "contact_loss_score": f"{metrics.contact_loss_score:.4f}",
                "rigid_rotation_deg": f"{metrics.rigid_rotation_deg:.4f}",
                "rigid_scale": f"{metrics.rigid_scale:.6f}",
                "rigid_inlier_ratio": f"{metrics.rigid_inlier_ratio:.4f}",
                "rigid_reprojection_error": (
                    f"{metrics.rigid_reprojection_error:.4f}"
                ),
                "rigid_points": metrics.rigid_points,
                "part_seed_index": (
                    metrics.part_seed_index
                    if metrics.part_seed_index is not None
                    else ""
                ),
                "track_id": metrics.track_id,
                "track_age_frames": metrics.track_age_frames,
                "track_continuity": f"{metrics.track_continuity:.4f}",
                "score": f"{metrics.score:.4f}",
                "auto_pause_eligible": result.safety.auto_pause_eligible,
                "auto_pause_evidence_frames": result.safety.evidence_frames,
                "auto_pause_blockers": json.dumps(
                    result.safety.blockers, ensure_ascii=False
                ),
                "bbox": json.dumps(metrics.bbox),
                "reason": metrics.reason,
            }
        )
        self._context.append(
            (result.frame_index, result.time_seconds, result.final_overlay.copy())
        )
        if result.transition or result.health_transition:
            label = result.transition or result.health_transition or "transition"
            self.save_snapshot(
                result,
                label,
                gate=gate,
                analysis_mode=analysis_mode,
            )
        if self.processed_frames % self.config.audit_flush_every == 0:
            self._frame_file.flush()

    def write_roi_artifacts(
        self,
        frame: np.ndarray,
        roi: np.ndarray,
        registration: np.ndarray,
        diagnostics: MaskDiagnostics | None,
    ) -> None:
        if self._roi_written:
            return
        self._roi_written = True
        cv2.imwrite(str(self.output_dir / "roi_mask.png"), roi)
        cv2.imwrite(str(self.output_dir / "registration_mask.png"), registration)
        preview = frame.copy()
        green = np.zeros_like(frame)
        green[:, :, 1] = 255
        blue = np.zeros_like(frame)
        blue[:, :, 0] = 255
        roi_selected = roi > 0
        reg_selected = registration > 0
        preview[roi_selected] = (
            preview[roi_selected].astype(np.float32) * 0.78
            + green[roi_selected].astype(np.float32) * 0.22
        ).astype(np.uint8)
        preview[reg_selected] = (
            preview[reg_selected].astype(np.float32) * 0.48
            + blue[reg_selected].astype(np.float32) * 0.52
        ).astype(np.uint8)
        cv2.imwrite(str(self.output_dir / "roi_preview.jpg"), preview)
        if diagnostics is not None:
            _atomic_write_json(
                self.output_dir / "roi_diagnostics.json",
                asdict(diagnostics),
            )

    def save_snapshot(
        self,
        result: DetectionResult,
        label: str,
        *,
        gate: GateMetrics | None = None,
        analysis_mode: str | None = None,
    ) -> None:
        event_id = result.event.event_id if result.event else 0
        directory = (
            self.events_dir
            / f"event_{event_id:04d}"
            / (f"{label}_frame_{result.frame_index:08d}")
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
        if self._context:
            context_dir = directory / "context_before"
            context_dir.mkdir(exist_ok=True)
            for frame_index, time_seconds, image in self._context:
                cv2.imwrite(
                    str(
                        context_dir / f"frame_{frame_index:08d}_{time_seconds:.3f}s.jpg"
                    ),
                    image,
                )
        payload = {
            "schema_version": 4,
            "frame_index": result.frame_index,
            "time_seconds": result.time_seconds,
            "state": result.state.value,
            "transition": result.transition,
            "health_transition": result.health_transition,
            "analysis_mode": analysis_mode,
            "alert_armed": result.alert_armed,
            "vision_health": asdict(result.vision_health),
            "frame_quality": asdict(result.frame_quality),
            "safety": asdict(result.safety),
            "registration": {
                "ok": result.registration.ok,
                "method": result.registration.method,
                "matches": result.registration.matches,
                "inlier_ratio": result.registration.inlier_ratio,
                "error": result.registration.error,
                "quality": result.registration.quality,
                "phase_response": result.registration.phase_response,
                "projected_area_ratio": (result.registration.projected_area_ratio),
                "condition_number": result.registration.condition_number,
                "patch_count": result.registration.patch_count,
                "patch_valid_count": result.registration.patch_valid_count,
                "patch_consensus": result.registration.patch_consensus,
                "patch_error_p90": result.registration.patch_error_p90,
                "patch_errors": result.registration.patch_errors,
                "reason": result.registration.reason,
                "homography": result.registration.homography.tolist(),
            },
            "gate": asdict(gate) if gate is not None else None,
            "metrics": asdict(result.metrics),
            "event": result.event.to_dict() if result.event else None,
        }
        _atomic_write_json(directory / "metrics.json", payload)

    def close(
        self,
        events: list[EventRecord],
        extra: dict[str, Any] | None = None,
    ) -> None:
        self._frame_file.flush()
        self._frame_file.close()
        event_fields = list(EventRecord.__dataclass_fields__.keys())
        with self.event_csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=event_fields)
            writer.writeheader()
            for event in events:
                writer.writerow(event.to_dict())
        config_payload = self.config.to_dict()
        config_hash = hashlib.sha256(
            json.dumps(config_payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        finished_at = datetime.now(timezone.utc)
        summary = {
            "schema_version": 4,
            "detector": "piece-shift-detector",
            "detector_version": __version__,
            "started_at": self.started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "input": self.input_path,
            "source_fps": self.fps,
            "processed_frames": self.processed_frames,
            "registration_failures": self.registration_failures,
            "vision_degraded_frames": self.vision_degraded_frames,
            "auto_pause_eligible_frames": self.auto_pause_eligible_frames,
            "monitoring_frames": self.monitoring_frames,
            "monitoring_unavailable_frames": (
                self.monitoring_unavailable_frames
            ),
            "monitoring_availability": (
                1.0
                - self.monitoring_unavailable_frames
                / max(1, self.monitoring_frames)
            ),
            "events": [event.to_dict() for event in events],
            "confirmed_shift_count": sum(
                event.status == "confirmed_shift" for event in events
            ),
            "pre_alert_only_count": sum(
                event.status == "pre_alert" for event in events
            ),
            "config_sha256": config_hash,
            "config": config_payload,
        }
        if extra:
            summary.update(extra)
        _atomic_write_json(self.summary_path, summary)


def _atomic_write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    temporary.replace(path)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "value"):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
