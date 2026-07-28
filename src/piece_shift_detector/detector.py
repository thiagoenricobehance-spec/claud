from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

import cv2
import numpy as np

from .config import DetectorConfig
from .health import VisionHealth, VisionHealthMonitor, VisionStatus
from .masks import MaskDiagnostics, MaskSpec
from .quality import FrameQuality, measure_frame_quality
from .stabilization import BedStabilizer, RegistrationResult
from .tracking import TemporalObjectTracker


class DetectorState(str, Enum):
    WARMUP = "warmup"
    STABLE = "stable"
    PRE_ALERT = "pre_alert"
    CONFIRMED_SHIFT = "confirmed_shift"
    COOLDOWN = "cooldown"


@dataclass(slots=True)
class CandidateMetrics:
    bbox: tuple[int, int, int, int] | None = None
    area_px: int = 0
    area_ratio: float = 0.0
    changed_mean: float = 0.0
    displacement_dx: float = 0.0
    displacement_dy: float = 0.0
    displacement_px: float = 0.0
    displacement_mm: float | None = None
    raw_anchor_motion_px: float = 0.0
    local_bed_motion_px: float = 0.0
    mass_displacement_px: float = 0.0
    anchor_coherence: float = 0.0
    previous_motion_px: float = 0.0
    flow_coherence: float = 0.0
    pair_balance: float = 0.0
    solidity: float = 0.0
    extent: float = 0.0
    edge_density: float = 0.0
    laplacian_mean: float = 0.0
    filamentarity: float = 0.0
    seed_change_ratio: float = 0.0
    contact_loss_score: float = 0.0
    rigid_rotation_deg: float = 0.0
    rigid_scale: float = 1.0
    rigid_inlier_ratio: float = 0.0
    rigid_reprojection_error: float = 0.0
    rigid_points: int = 0
    track_id: int = 0
    track_age_frames: int = 0
    track_continuity: float = 0.0
    centroid_x: float = 0.0
    centroid_y: float = 0.0
    part_seed_index: int | None = None
    score: float = 0.0
    reason: str = ""


@dataclass(slots=True, frozen=True)
class SparseRigidPose:
    dx: float = 0.0
    dy: float = 0.0
    displacement: float = 0.0
    coherence: float = 0.0
    rotation_deg: float = 0.0
    scale: float = 1.0
    inlier_ratio: float = 0.0
    reprojection_error: float = 0.0
    points: int = 0


@dataclass(slots=True, frozen=True)
class SparseFlowField:
    source: np.ndarray
    target: np.ndarray
    shape: tuple[int, int]


@dataclass(slots=True)
class FrameEvidence:
    frame_index: int
    time_seconds: float
    score: float
    displacement_px: float
    metrics: CandidateMetrics


@dataclass(slots=True)
class EventRecord:
    event_id: int
    track_id: int
    trigger_type: str
    pre_alert_frame: int
    pre_alert_time: float
    first_evidence_frame: int
    first_evidence_time: float
    pre_alert_reason: str
    confirmed_frame: int | None = None
    confirmed_time: float | None = None
    first_confirm_evidence_frame: int | None = None
    first_confirm_evidence_time: float | None = None
    confirmed_reason: str | None = None
    end_frame: int | None = None
    end_time: float | None = None
    duration_seconds: float = 0.0
    last_evidence_frame: int | None = None
    last_evidence_time: float | None = None
    evidence_duration_seconds: float = 0.0
    confirmed_latched: bool = False
    max_area_px: int = 0
    max_displacement_px: float = 0.0
    max_displacement_mm: float | None = None
    max_score: float = 0.0
    auto_pause_eligible: bool = False
    reason: str = ""
    status: str = "pre_alert"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DetectionResult:
    frame_index: int
    time_seconds: float
    state: DetectorState
    transition: str | None
    health_transition: str | None
    registration: RegistrationResult
    frame_quality: FrameQuality
    vision_health: VisionHealth
    alert_armed: bool
    metrics: CandidateMetrics
    safety: SafetyDecision
    current: np.ndarray
    baseline: np.ndarray
    previous: np.ndarray
    diff_mask: np.ndarray
    diff_overlay: np.ndarray
    flow_overlay: np.ndarray
    final_overlay: np.ndarray
    event: EventRecord | None


@dataclass(slots=True, frozen=True)
class SafetyDecision:
    """Advisory decision; this module never sends a printer command."""

    auto_pause_eligible: bool
    evidence_frames: int
    blockers: tuple[str, ...]
    reason: str


class PieceShiftDetector:
    """Detect coherent, persistent part translation relative to the print bed."""

    def __init__(
        self,
        config: DetectorConfig | None = None,
        mask_spec: MaskSpec | None = None,
    ) -> None:
        self.config = config or DetectorConfig()
        self.config.validate()
        self.mask_spec = mask_spec or MaskSpec()
        self.state = DetectorState.WARMUP
        self._stabilizer: BedStabilizer | None = None
        self._roi: np.ndarray | None = None
        self._registration_mask: np.ndarray | None = None
        self._registration_patches: list[np.ndarray] = []
        self._ignore_mask: np.ndarray | None = None
        self._part_seed_masks: list[np.ndarray] = []
        self._metric_homography: np.ndarray | None = None
        self._mask_diagnostics: MaskDiagnostics | None = None
        self._warmup: list[np.ndarray] = []
        self._baseline_float: np.ndarray | None = None
        self._previous: np.ndarray | None = None
        self._history: deque[FrameEvidence] = deque(maxlen=512)
        self._events: list[EventRecord] = []
        self._active_event: EventRecord | None = None
        self._clear_count = 0
        self._cooldown_count = 0
        self._cooldown_started_at: float | None = None
        self._last_evidence_time: float | None = None
        self._pause_evidence_count = 0
        self._registration_failures = 0
        self._scene_resets = 0
        self._health_monitor = VisionHealthMonitor(self.config)
        self._health = self._health_monitor.warming()
        self._tracker = TemporalObjectTracker(self.config)
        self._last_time_seconds: float | None = None
        self._working_shape: tuple[int, int] | None = None
        self._alert_armed_at = float("inf")

    @property
    def events(self) -> list[EventRecord]:
        return list(self._events)

    @property
    def ready(self) -> bool:
        return self._baseline_float is not None

    @property
    def scene_resets(self) -> int:
        return self._scene_resets

    @property
    def vision_health(self) -> VisionHealth:
        return self._health

    @property
    def mask_diagnostics(self) -> MaskDiagnostics | None:
        return self._mask_diagnostics

    @property
    def roi_mask(self) -> np.ndarray | None:
        return None if self._roi is None else self._roi.copy()

    @property
    def registration_mask(self) -> np.ndarray | None:
        return (
            None if self._registration_mask is None else self._registration_mask.copy()
        )

    @property
    def alert_armed(self) -> bool:
        return bool(
            self.ready
            and self._last_time_seconds is not None
            and self._last_time_seconds >= self._alert_armed_at
            and self._health.confirmation_allowed
        )

    def process(
        self,
        frame: np.ndarray,
        frame_index: int,
        time_seconds: float,
        *,
        external_suspicion: bool | None = None,
        external_trigger: bool = False,
    ) -> DetectionResult | None:
        _validate_frame(frame, frame_index, time_seconds)
        if (
            self._last_time_seconds is not None
            and time_seconds < self._last_time_seconds
        ):
            raise ValueError("time_seconds must be monotonic")
        analysis_gap = (
            self._last_time_seconds is not None
            and time_seconds - self._last_time_seconds
            > self.config.max_analysis_gap_seconds
        )
        self._last_time_seconds = time_seconds
        frame = self._resize(frame)
        if self._stabilizer is None:
            self._initialize(frame)

        assert self._stabilizer is not None
        registration = self._stabilizer.align(frame)
        current = registration.frame
        assert self._roi is not None
        assert self._registration_mask is not None
        quality_reference = (
            self._previous
            if self._previous is not None
            else self._stabilizer.reference
        )
        frame_quality = measure_frame_quality(
            current,
            quality_reference,
            self._roi,
            self._registration_mask,
            self.config,
        )

        if registration.ok:
            self._registration_failures = 0
        else:
            self._registration_failures += 1
            if self._registration_failures >= self.config.scene_reset_failures:
                self._begin_scene_warmup(frame, frame_index, time_seconds)
                return None

        self._health, health_transition = self._health_monitor.update(
            registration,
            frame_quality,
            baseline_ready=self.ready,
        )
        if self.ready and not self._health.confirmation_allowed:
            self._alert_armed_at = max(
                self._alert_armed_at,
                time_seconds + self.config.alert_arming_seconds,
            )

        if not self.ready:
            self._warmup.append(current)
            if len(self._warmup) >= self.config.warmup_frames:
                recent_count = max(
                    1, min(self.config.warmup_recent_frames, len(self._warmup))
                )
                median = np.median(
                    np.stack(self._warmup[-recent_count:]), axis=0
                ).astype(np.uint8)
                self._baseline_float = median.astype(np.float32)
                self._previous = current.copy()
                assert self._registration_mask is not None
                self._stabilizer = BedStabilizer(
                    median,
                    self._registration_mask,
                    self.config,
                    self._registration_patches,
                )
                self._health = self._health_monitor.reset()
                self.state = DetectorState.STABLE
                self._alert_armed_at = time_seconds + self.config.alert_arming_seconds
            return None

        assert self._baseline_float is not None
        assert self._previous is not None
        assert self._roi is not None
        baseline = np.clip(self._baseline_float, 0, 255).astype(np.uint8)
        previous = self._previous

        if analysis_gap:
            # Optical flow over a long stream outage is meaningless. Preserve
            # the long-term baseline, discard short-term votes, and re-anchor.
            self._previous = current.copy()
            self._history.clear()
            self._tracker.reset()
            self._pause_evidence_count = 0
            self._alert_armed_at = time_seconds + self.config.alert_arming_seconds
            return None

        normalized_current = _photometric_align(
            current, baseline, self._registration_mask
        )
        normalized_previous = _photometric_align(
            previous, baseline, self._registration_mask
        )
        diff_score, diff_mask = self._segment_change(normalized_current, baseline)
        previous_score, previous_mask = self._segment_change(
            normalized_current, normalized_previous, against_previous=True
        )
        flow = _dense_flow(
            cv2.cvtColor(normalized_previous, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(normalized_current, cv2.COLOR_BGR2GRAY),
            self.config.dense_flow_scale,
        )

        metrics, candidate_mask = self._best_candidate(
            baseline,
            normalized_current,
            normalized_previous,
            diff_score,
            diff_mask,
            previous_score,
            previous_mask,
            flow,
            frame_index,
        )
        transition = self._update_state(
            metrics,
            frame_index,
            time_seconds,
            self._health,
            external_suspicion=external_suspicion,
            external_trigger=external_trigger,
        )
        event_for_result = self._active_event
        if (
            transition in ("confirmed_shift_ended", "pre_alert_cleared")
            and self._events
        ):
            event_for_result = self._events[-1]
        self._adapt_baseline(
            normalized_current,
            candidate_mask,
            metrics,
            external_suspicion=external_suspicion,
        )
        self._update_part_seed(metrics)
        self._previous = current.copy()

        safety = self._safety_decision(metrics, self._health)
        if self._active_event is not None and safety.auto_pause_eligible:
            self._active_event.auto_pause_eligible = True

        diff_overlay = _diff_overlay(current, diff_mask, metrics.bbox)
        flow_overlay = _flow_overlay(
            current,
            flow,
            self.config.kernel_px(
                self.config.flow_grid_step, current.shape[:2], minimum=7
            ),
            metrics.bbox,
        )
        final_overlay = _final_overlay(
            current,
            metrics,
            self.state,
            transition,
            event_for_result,
            registration,
            self._health,
            self.alert_armed,
            safety,
            frame_index,
            time_seconds,
        )
        return DetectionResult(
            frame_index=frame_index,
            time_seconds=time_seconds,
            state=self.state,
            transition=transition,
            health_transition=health_transition,
            registration=registration,
            frame_quality=frame_quality,
            vision_health=self._health,
            alert_armed=self.alert_armed,
            metrics=metrics,
            safety=safety,
            current=current,
            baseline=baseline,
            previous=previous,
            diff_mask=diff_mask,
            diff_overlay=diff_overlay,
            flow_overlay=flow_overlay,
            final_overlay=final_overlay,
            event=event_for_result,
        )

    def finish(self, frame_index: int, time_seconds: float) -> None:
        if self._active_event is not None:
            self._close_event(frame_index, time_seconds)

    def _initialize(self, frame: np.ndarray) -> None:
        scale = frame.shape[1] / max(1, self._source_width)
        scaled_spec = self.mask_spec.scaled(scale)
        self._roi, self._registration_mask, self._ignore_mask = scaled_spec.build(
            frame.shape[:2],
            margin_ratio=self.config.roi_margin_ratio,
            registration_band_ratio=self.config.registration_band_ratio,
        )
        self._working_shape = frame.shape[:2]
        self._mask_diagnostics = scaled_spec.diagnose(
            frame,
            self._roi,
            self._registration_mask,
            min_roi_area_ratio=self.config.min_roi_area_ratio,
            max_roi_area_ratio=self.config.max_roi_area_ratio,
            min_registration_area_ratio=self.config.min_registration_area_ratio,
            min_registration_texture_std=self.config.min_registration_texture_std,
        )
        if not self._mask_diagnostics.valid:
            raise ValueError(
                "Unsafe ROI/registration mask: "
                + "; ".join(self._mask_diagnostics.issues)
            )
        self._part_seed_masks = scaled_spec.build_part_seeds(frame.shape[:2], self._roi)
        self._registration_patches = scaled_spec.build_registration_patches(
            frame.shape[:2],
            self._roi,
            self._registration_mask,
        )
        if scaled_spec.metric_calibration is not None:
            self._metric_homography = scaled_spec.metric_calibration.homography()
        self._stabilizer = BedStabilizer(
            frame,
            self._registration_mask,
            self.config,
            self._registration_patches,
        )

    def _begin_scene_warmup(
        self, frame: np.ndarray, frame_index: int, time_seconds: float
    ) -> None:
        """Relearn the reference after a persistent cut or camera reposition."""

        if self._active_event is not None:
            self._close_event(frame_index, time_seconds)
        self._warmup.clear()
        self._baseline_float = None
        self._previous = None
        self._history.clear()
        self._active_event = None
        self._clear_count = 0
        self._cooldown_count = 0
        self._cooldown_started_at = None
        self._last_evidence_time = None
        self._pause_evidence_count = 0
        self._registration_failures = 0
        self._scene_resets += 1
        self._tracker.reset()
        self._health = self._health_monitor.reset()
        self._alert_armed_at = float("inf")
        self.state = DetectorState.WARMUP
        assert self._registration_mask is not None
        self._stabilizer = BedStabilizer(
            frame,
            self._registration_mask,
            self.config,
            self._registration_patches,
        )
        self._warmup.append(frame.copy())

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        self._source_width = frame.shape[1]
        height, width = frame.shape[:2]
        scales = [1.0]
        if self.config.max_width > 0:
            scales.append(self.config.max_width / max(1, width))
        if self.config.max_working_diagonal_px > 0:
            scales.append(
                self.config.max_working_diagonal_px
                / max(1.0, float(np.hypot(width, height)))
            )
        scale = min(scales)
        if scale >= 1.0:
            return frame
        return cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    def _segment_change(
        self,
        current: np.ndarray,
        reference: np.ndarray,
        *,
        against_previous: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        intensity = cv2.absdiff(current_gray, reference_gray).astype(np.float32)
        current_gradient = _gradient(current_gray)
        reference_gradient = _gradient(reference_gray)
        gradient = cv2.absdiff(current_gradient, reference_gradient).astype(np.float32)
        score = 0.68 * intensity + 0.32 * gradient

        assert self._registration_mask is not None
        noise_values = score[self._registration_mask > 0]
        median = float(np.median(noise_values)) if noise_values.size else 0.0
        mad = (
            float(np.median(np.abs(noise_values - median)))
            if noise_values.size
            else 0.0
        )
        floor = self.config.min_diff_threshold * (0.72 if against_previous else 1.0)
        threshold = max(floor, median + self.config.diff_mad_multiplier * max(mad, 1.0))
        binary = np.where(score >= threshold, 255, 0).astype(np.uint8)
        assert self._roi is not None
        binary = cv2.bitwise_and(binary, self._roi)

        kernel_size = self.config.kernel_px(
            self.config.morphology_kernel, current.shape[:2]
        )
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        return score, binary

    def _best_candidate(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        previous: np.ndarray,
        diff_score: np.ndarray,
        diff_mask: np.ndarray,
        previous_score: np.ndarray,
        previous_mask: np.ndarray,
        flow: np.ndarray,
        frame_index: int,
    ) -> tuple[CandidateMetrics, np.ndarray]:
        assert self._roi is not None
        shape = self._roi.shape
        baseline_gray = cv2.cvtColor(baseline, cv2.COLOR_BGR2GRAY)
        current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
        current_edges = cv2.Canny(current_gray, 50, 150)
        current_laplacian = np.abs(cv2.Laplacian(current_gray, cv2.CV_32F, ksize=3))
        roi_area = max(1, int(np.count_nonzero(self._roi)))
        min_area = max(
            self.config.area_px(self.config.min_changed_area_px, shape),
            round(roi_area * self.config.min_changed_area_ratio),
        )
        max_area = round(roi_area * self.config.max_changed_area_ratio)
        contours, _ = cv2.findContours(
            diff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        baseline_sparse = _build_sparse_flow_field(
            baseline_gray,
            current_gray,
            self._roi,
            self.config,
            max_corners=self.config.sparse_global_max_corners,
        )
        previous_sparse = _build_sparse_flow_field(
            previous_gray,
            current_gray,
            self._roi,
            self.config,
            max_corners=self.config.sparse_global_max_corners,
        )

        candidates: list[CandidateMetrics] = []
        candidate_masks: dict[int, np.ndarray] = {}
        for contour in contours:
            area = int(cv2.contourArea(contour))
            if area < min_area or area > max_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            aspect = max(width / max(height, 1), height / max(width, 1))
            extent = area / max(1, width * height)
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            solidity = area / max(1.0, hull_area)
            if (
                aspect > self.config.max_component_aspect
                or extent < self.config.min_component_extent
                or solidity < self.config.min_component_solidity
            ):
                continue

            component = np.zeros_like(diff_mask)
            cv2.drawContours(component, [contour], -1, 255, -1)
            support, part_seed_index = self._candidate_support(component)
            seed_change_ratio = 0.0
            if part_seed_index is not None:
                seed = self._part_seed_masks[part_seed_index]
                seed_area = max(1, int(np.count_nonzero(seed)))
                seed_change_ratio = float(
                    np.count_nonzero(cv2.bitwise_and(diff_mask, seed)) / seed_area
                )
            support_contours, _ = cv2.findContours(
                support, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if support_contours:
                support_bbox = cv2.boundingRect(
                    max(support_contours, key=cv2.contourArea)
                )
            else:
                support_bbox = (x, y, width, height)
            display_bbox = _union_bbox(support_bbox, (x, y, width, height))

            mass_pose = _pose_from_sparse_flow(
                baseline_sparse,
                support,
                self.config,
            )
            mass_displacement = mass_pose.displacement
            support_x, support_y, support_width, support_height = support_bbox
            anchor_start = support_y + round(
                support_height * (1.0 - self.config.anchor_band_ratio)
            )
            # The anchor is the lower band of the tracked physical mass, not
            # merely the lower band of changed pixels. This is what separates
            # vertical print growth from a footprint sliding on the bed.
            anchor = support.copy()
            anchor[:anchor_start, :] = 0
            anchor = cv2.bitwise_and(anchor, self._roi)
            anchor_pose = _pose_from_sparse_flow(
                previous_sparse,
                anchor,
                self.config,
            )
            raw_dx = anchor_pose.dx
            raw_dy = anchor_pose.dy
            raw_anchor_motion = anchor_pose.displacement
            anchor_coherence = anchor_pose.coherence
            local_bed = _distance_annulus(
                support,
                self.config.kernel_px(101, shape),
                self.config.kernel_px(25, shape),
            )
            local_bed = cv2.bitwise_and(local_bed, self._roi)
            changed_union = cv2.bitwise_or(diff_mask, previous_mask)
            local_bed = cv2.bitwise_and(
                local_bed,
                cv2.bitwise_not(
                    cv2.dilate(
                        changed_union,
                        cv2.getStructuringElement(
                            cv2.MORPH_ELLIPSE,
                            (
                                self.config.kernel_px(9, shape),
                                self.config.kernel_px(9, shape),
                            ),
                        ),
                    )
                ),
            )
            bed_pose = _pose_from_sparse_flow(
                previous_sparse,
                local_bed,
                self.config,
            )
            bed_dx = bed_pose.dx
            bed_dy = bed_pose.dy
            local_bed_motion = bed_pose.displacement
            bed_coherence = bed_pose.coherence
            if local_bed_motion > self.config.px(
                self.config.max_local_bed_motion_px, shape
            ):
                # Registration already maps the frame into bed coordinates.
                # A large "bed" vector here is almost always LK locking onto
                # repeated part texture in the surrounding ring.
                bed_coherence = 0.0
            if anchor_coherence > 0.0:
                dx = raw_dx - bed_dx if bed_coherence > 0.0 else raw_dx
                dy = raw_dy - bed_dy if bed_coherence > 0.0 else raw_dy
            else:
                # Never turn a failed part track into a large residual by
                # subtracting bed motion from zero.
                dx = 0.0
                dy = 0.0
            displacement = float(np.hypot(dx, dy))
            previous_motion, dense_coherence = _dense_motion(flow, support)
            coherence = max(anchor_coherence, dense_coherence)
            pair_balance = _paired_change_balance(
                baseline, current, support, self.config.min_diff_threshold
            )
            changed_mean = float(diff_score[component > 0].mean())
            area_ratio = area / roi_area
            support_selected = support > 0
            edge_density = (
                float(np.mean(current_edges[support_selected] > 0))
                if np.any(support_selected)
                else 0.0
            )
            laplacian_mean = (
                float(np.mean(current_laplacian[support_selected]))
                if np.any(support_selected)
                else 0.0
            )
            filamentarity = 0.5 * _ramp(
                edge_density,
                self.config.filament_edge_density_low,
                self.config.filament_edge_density_high,
            ) + 0.5 * _ramp(
                laplacian_mean,
                self.config.filament_laplacian_low,
                self.config.filament_laplacian_high,
            )
            pre_anchor_px = self.config.px(self.config.min_pre_anchor_shift_px, shape)
            confirm_anchor_px = self.config.px(
                self.config.min_confirm_anchor_shift_px, shape
            )
            pre_mass_px = self.config.px(self.config.min_pre_shift_px, shape)
            confirm_mass_px = self.config.px(self.config.min_confirm_shift_px, shape)
            previous_motion_px = self.config.px(
                self.config.min_previous_motion_px, shape
            )
            contact_loss_motion_px = self.config.px(
                self.config.contact_loss_min_motion_px, shape
            )

            area_score = _clamp(area / max(1.0, min_area * 4.0))
            displacement_score = _ramp(
                displacement,
                pre_anchor_px,
                confirm_anchor_px * 1.7,
            )
            mass_displacement_score = _ramp(
                mass_displacement,
                pre_mass_px,
                confirm_mass_px * 2.0,
            )
            motion_score = _ramp(
                previous_motion,
                previous_motion_px,
                confirm_mass_px,
            )
            coherence_score = _ramp(coherence, self.config.min_flow_coherence, 0.92)
            pair_score = _ramp(pair_balance, self.config.min_pair_balance, 0.82)
            object_score = 0.55 * _clamp(solidity) + 0.45 * _clamp(extent / 0.65)
            contact_loss_score = (
                0.28
                * _ramp(
                    seed_change_ratio,
                    self.config.contact_loss_min_seed_change_ratio,
                    max(
                        self.config.contact_loss_min_seed_change_ratio * 6.0,
                        0.22,
                    ),
                )
                + 0.32
                * _ramp(
                    previous_motion,
                    contact_loss_motion_px,
                    contact_loss_motion_px * 2.5,
                )
                + 0.22
                * _ramp(
                    coherence,
                    self.config.contact_loss_min_flow_coherence,
                    0.98,
                )
                + 0.18
                * _ramp(
                    pair_balance,
                    self.config.contact_loss_min_pair_balance,
                    0.82,
                )
                if part_seed_index is not None
                else 0.0
            )
            score = (
                0.32 * displacement_score
                + 0.08 * mass_displacement_score
                + 0.16 * motion_score
                + 0.14 * coherence_score
                + 0.12 * pair_score
                + 0.09 * area_score
                + 0.09 * object_score
            )

            gates = []
            if displacement < pre_anchor_px:
                gates.append("bed-contact anchor stayed fixed")
            if anchor_coherence < self.config.min_anchor_coherence:
                gates.append("bed-contact motion not coherent")
            if pair_balance < self.config.min_pair_balance:
                gates.append("no paired vacated/occupied mass")
            if coherence < self.config.min_flow_coherence:
                gates.append("motion not coherent")
            if previous_motion < previous_motion_px and displacement < confirm_mass_px:
                gates.append("no immediate or accumulated motion")
            if local_bed_motion > self.config.px(
                self.config.max_local_bed_motion_px, shape
            ):
                gates.append("local bed motion is unstable")
            if filamentarity > self.config.max_filamentarity:
                gates.append("filamentary/deformable texture")
            if gates:
                score *= 0.42

            reasons = [
                f"bed-contact displacement {displacement:.2f}px",
                f"raw anchor {raw_anchor_motion:.2f}px",
                f"local bed {local_bed_motion:.2f}px",
                f"whole-mass displacement {mass_displacement:.2f}px",
                f"paired-change balance {pair_balance:.2f}",
                f"anchor coherence {anchor_coherence:.2f}",
                f"filamentarity {filamentarity:.2f}",
                f"seed change {seed_change_ratio:.3f}",
                f"contact-loss score {contact_loss_score:.2f}",
                f"rigid pose {mass_pose.inlier_ratio:.2f} inliers/"
                f"{mass_pose.rotation_deg:.1f}deg/"
                f"{mass_pose.scale:.3f}x",
            ]
            if gates:
                reasons.append("gated: " + "; ".join(gates))
            displacement_mm = self._vector_to_mm(
                support_x + support_width / 2.0,
                support_y + support_height * (1.0 - self.config.anchor_band_ratio / 2),
                dx,
                dy,
            )
            candidate = CandidateMetrics(
                bbox=display_bbox,
                area_px=area,
                area_ratio=area_ratio,
                changed_mean=changed_mean,
                displacement_dx=dx,
                displacement_dy=dy,
                displacement_px=displacement,
                displacement_mm=displacement_mm,
                raw_anchor_motion_px=raw_anchor_motion,
                local_bed_motion_px=local_bed_motion,
                mass_displacement_px=mass_displacement,
                anchor_coherence=anchor_coherence,
                previous_motion_px=previous_motion,
                flow_coherence=coherence,
                pair_balance=pair_balance,
                solidity=solidity,
                extent=extent,
                edge_density=edge_density,
                laplacian_mean=laplacian_mean,
                filamentarity=filamentarity,
                seed_change_ratio=seed_change_ratio,
                contact_loss_score=float(_clamp(contact_loss_score)),
                rigid_rotation_deg=mass_pose.rotation_deg,
                rigid_scale=mass_pose.scale,
                rigid_inlier_ratio=mass_pose.inlier_ratio,
                rigid_reprojection_error=mass_pose.reprojection_error,
                rigid_points=mass_pose.points,
                centroid_x=support_x + support_width / 2.0,
                centroid_y=support_y + support_height / 2.0,
                part_seed_index=part_seed_index,
                score=float(_clamp(score)),
                reason=", ".join(reasons),
            )
            candidates.append(candidate)
            candidate_masks[id(candidate)] = component

        preferred = (
            self._active_event.track_id if self._active_event is not None else None
        )
        selected = self._tracker.update(
            candidates, frame_index, preferred_track_id=preferred
        )
        if selected is None:
            return (
                CandidateMetrics(reason="no object-like persistent change"),
                np.zeros_like(diff_mask),
            )
        return selected, candidate_masks[id(selected)]

    def _candidate_support(
        self, component: np.ndarray
    ) -> tuple[np.ndarray, int | None]:
        assert self._roi is not None
        shape = component.shape
        association_kernel = self.config.kernel_px(31, shape)
        neighborhood = cv2.dilate(
            component,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (association_kernel, association_kernel)
            ),
        )
        component_area = max(1, int(np.count_nonzero(component)))
        best_index: int | None = None
        best_overlap = 0.0
        for index, seed in enumerate(self._part_seed_masks):
            overlap = np.count_nonzero(cv2.bitwise_and(neighborhood, seed))
            ratio = float(overlap / component_area)
            if ratio > best_overlap:
                best_overlap = ratio
                best_index = index

        if best_index is None or best_overlap < 0.04:
            component_contours, _ = cv2.findContours(
                component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            component_bbox = (
                cv2.boundingRect(max(component_contours, key=cv2.contourArea))
                if component_contours
                else None
            )
            if component_bbox is not None:
                cx, cy, cw, ch = component_bbox
                for index, seed in enumerate(self._part_seed_masks):
                    seed_contours, _ = cv2.findContours(
                        seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    if not seed_contours:
                        continue
                    sx, sy, sw, sh = cv2.boundingRect(
                        max(seed_contours, key=cv2.contourArea)
                    )
                    horizontal_overlap = max(
                        0, min(cx + cw, sx + sw) - max(cx, sx)
                    ) / max(1, min(cw, sw))
                    vertical_gap = max(0, sy - (cy + ch), cy - (sy + sh))
                    if horizontal_overlap >= 0.28 and vertical_gap <= max(ch, sh) * 0.8:
                        best_index = index
                        best_overlap = 0.04
                        break

        if best_index is not None and best_overlap >= 0.04:
            support = self._part_seed_masks[best_index].copy()
            expansion = self.config.kernel_px(9, shape)
            support = cv2.dilate(
                support,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (expansion, expansion)),
            )
            return cv2.bitwise_and(support, self._roi), best_index

        expansion = self.config.kernel_px(self.config.morphology_kernel * 3, shape)
        support = cv2.dilate(
            component,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (expansion, expansion)),
        )
        return cv2.bitwise_and(support, self._roi), None

    def _update_state(
        self,
        metrics: CandidateMetrics,
        frame_index: int,
        time_seconds: float,
        health: VisionHealth,
        *,
        external_suspicion: bool | None,
        external_trigger: bool,
    ) -> str | None:
        assert self._working_shape is not None
        shape = self._working_shape
        pre_anchor_px = self.config.px(self.config.min_pre_anchor_shift_px, shape)
        confirm_anchor_px = self.config.px(
            self.config.min_confirm_anchor_shift_px, shape
        )
        strong_pre_residual_px = self.config.px(
            self.config.strong_pre_residual_px, shape
        )
        strong_pre_raw_px = self.config.px(self.config.strong_pre_raw_anchor_px, shape)
        strong_confirm_px = self.config.px(
            self.config.strong_confirm_residual_px, shape
        )
        confirm_mass_px = self.config.px(self.config.min_confirm_shift_px, shape)
        persistent_mass_px = self.config.px(
            self.config.persistent_confirm_mass_px, shape
        )
        persistent_anchor_px = self.config.px(
            self.config.persistent_confirm_anchor_px, shape
        )
        mass_instability_px = self.config.px(self.config.mass_instability_pre_px, shape)
        contact_loss_motion_px = self.config.px(
            self.config.contact_loss_min_motion_px, shape
        )
        local_bed_motion_limit = self.config.px(
            self.config.max_local_bed_motion_px, shape
        )
        alert_armed = bool(
            time_seconds >= self._alert_armed_at and health.confirmation_allowed
        )
        local_bed_stable = bool(metrics.local_bed_motion_px <= local_bed_motion_limit)
        evidence = FrameEvidence(
            frame_index=frame_index,
            time_seconds=time_seconds,
            score=metrics.score,
            displacement_px=metrics.displacement_px,
            metrics=metrics,
        )
        self._history.append(evidence)
        oldest = time_seconds - max(
            self.config.pre_window_seconds,
            self.config.confirm_window_seconds,
            self.config.clear_seconds,
        )
        while self._history and self._history[0].time_seconds < oldest:
            self._history.popleft()

        registration_allowed = (
            health.status in (VisionStatus.HEALTHY, VisionStatus.DEGRADED)
            and self._registration_failures <= self.config.registration_failure_grace
        )
        seed_constraint_ok = bool(
            not self._part_seed_masks or metrics.part_seed_index is not None
        )
        normal_pre_hit = bool(
            alert_armed
            and registration_allowed
            and seed_constraint_ok
            and local_bed_stable
            and metrics.score >= self.config.pre_alert_score
            and metrics.displacement_px >= pre_anchor_px
            and metrics.anchor_coherence >= self.config.min_anchor_coherence
            and metrics.filamentarity <= self.config.max_filamentarity
            and metrics.track_id > 0
            and metrics.track_age_frames >= self.config.min_track_age_pre
        )
        bbox_height_ratio = 0.0
        if metrics.bbox is not None:
            _, _, bbox_width, bbox_height = metrics.bbox
            bbox_height_ratio = bbox_height / max(1, bbox_width)
        strong_pre_hit = bool(
            alert_armed
            and external_suspicion is True
            and seed_constraint_ok
            and local_bed_stable
            and metrics.score >= self.config.pre_alert_score
            and metrics.displacement_px >= strong_pre_residual_px
            and metrics.raw_anchor_motion_px >= strong_pre_raw_px
            and metrics.mass_displacement_px >= confirm_mass_px
            and metrics.anchor_coherence >= self.config.min_anchor_coherence
            and metrics.pair_balance >= self.config.min_pair_balance
            and metrics.filamentarity <= self.config.max_filamentarity
            and metrics.track_id > 0
            and bbox_height_ratio >= self.config.strong_pre_min_bbox_height_ratio
        )
        mass_instability_pre_hit = bool(
            alert_armed
            and external_trigger
            and seed_constraint_ok
            and metrics.score >= self.config.mass_instability_pre_score
            and metrics.mass_displacement_px >= mass_instability_px
            and metrics.pair_balance >= self.config.min_pair_balance
            and metrics.filamentarity <= self.config.max_filamentarity
            and metrics.track_id > 0
            and metrics.track_continuity >= 0.55
            and metrics.area_px > 0
        )
        contact_loss_pre_hit = bool(
            alert_armed
            and external_trigger
            and metrics.part_seed_index is not None
            and metrics.contact_loss_score >= self.config.contact_loss_min_score
            and metrics.previous_motion_px >= contact_loss_motion_px
            and metrics.flow_coherence >= self.config.contact_loss_min_flow_coherence
            and metrics.pair_balance >= self.config.contact_loss_min_pair_balance
            and metrics.seed_change_ratio
            >= self.config.contact_loss_min_seed_change_ratio
            and metrics.filamentarity <= self.config.max_filamentarity
            and metrics.track_id > 0
            and metrics.track_continuity >= 0.55
        )
        pre_hit = bool(
            normal_pre_hit
            or strong_pre_hit
            or mass_instability_pre_hit
            or contact_loss_pre_hit
        )
        same_event_track = bool(
            self._active_event is None
            or metrics.track_id == self._active_event.track_id
        )
        normal_confirm_hit = bool(
            health.confirmation_allowed
            and same_event_track
            and seed_constraint_ok
            and local_bed_stable
            and metrics.score >= self.config.confirmed_score
            and metrics.displacement_px >= confirm_anchor_px
            and metrics.anchor_coherence >= self.config.min_anchor_coherence
            and metrics.filamentarity <= self.config.max_filamentarity
        )
        strong_confirm_hit = bool(
            normal_confirm_hit
            and metrics.displacement_px >= strong_confirm_px
            and metrics.raw_anchor_motion_px >= strong_confirm_px
            and metrics.pair_balance >= self.config.min_pair_balance
        )
        prior_motion_qualified = bool(
            self._active_event is not None
            and self._active_event.max_score
            >= max(self.config.confirmed_score, self.config.persistent_confirm_score)
            and self._active_event.max_displacement_px
            >= max(confirm_anchor_px, persistent_anchor_px)
        )
        persistent_shift_hit = bool(
            health.confirmation_allowed
            and same_event_track
            and self.state == DetectorState.PRE_ALERT
            and prior_motion_qualified
            and metrics.mass_displacement_px >= persistent_mass_px
            and metrics.pair_balance >= self.config.min_pair_balance
            and metrics.filamentarity <= self.config.max_filamentarity
            and seed_constraint_ok
            and metrics.track_continuity >= 0.55
            and metrics.area_px > 0
        )
        contact_loss_persistent_hit = bool(
            health.confirmation_allowed
            and same_event_track
            and self.state == DetectorState.PRE_ALERT
            and self._active_event is not None
            and self._active_event.trigger_type == "contact_loss"
            and metrics.part_seed_index is not None
            and metrics.seed_change_ratio
            >= self.config.contact_loss_min_seed_change_ratio
            and metrics.filamentarity <= self.config.max_filamentarity
            and metrics.track_continuity >= 0.55
            and metrics.area_px > 0
        )
        confirm_hit = bool(
            normal_confirm_hit or persistent_shift_hit or contact_loss_persistent_hit
        )

        if self.state == DetectorState.COOLDOWN:
            self._cooldown_count += 1
            elapsed = (
                time_seconds - self._cooldown_started_at
                if self._cooldown_started_at is not None
                else 0.0
            )
            if strong_pre_hit or contact_loss_pre_hit:
                # A high-energy physical jump must not be hidden by cooldown
                # from an earlier weak/pre-alert-only event.
                self.state = DetectorState.STABLE
                self._cooldown_count = 0
                self._cooldown_started_at = None
                self._history.clear()
                self._history.append(evidence)
            elif (
                self._cooldown_count >= self.config.cooldown_frames
                and elapsed >= self.config.cooldown_seconds
            ):
                self.state = DetectorState.STABLE
                self._cooldown_count = 0
                self._cooldown_started_at = None
                self._history.clear()
                return None
            else:
                return None

        pre_evidence = [
            item
            for item in list(self._history)[-self.config.pre_window :]
            if item.score >= self.config.pre_alert_score
            and item.displacement_px >= pre_anchor_px
            and item.metrics.anchor_coherence >= self.config.min_anchor_coherence
            and item.metrics.local_bed_motion_px <= local_bed_motion_limit
            and item.metrics.filamentarity <= self.config.max_filamentarity
            and (not self._part_seed_masks or item.metrics.part_seed_index is not None)
            and item.metrics.track_id == metrics.track_id
            and time_seconds - item.time_seconds <= self.config.pre_window_seconds
        ]
        confirm_evidence = []
        for item in list(self._history)[-self.config.confirm_window :]:
            after_pre_alert = bool(
                self._active_event is not None
                and item.frame_index > self._active_event.pre_alert_frame
            )
            same_track = bool(
                self._active_event is not None
                and item.metrics.track_id == self._active_event.track_id
            )
            anchor_confirm = (
                after_pre_alert
                and same_track
                and item.score >= self.config.confirmed_score
                and item.displacement_px >= confirm_anchor_px
                and item.metrics.anchor_coherence >= self.config.min_anchor_coherence
                and item.metrics.filamentarity <= self.config.max_filamentarity
                and (
                    not self._part_seed_masks
                    or item.metrics.part_seed_index is not None
                )
                and time_seconds - item.time_seconds
                <= self.config.confirm_window_seconds
            )
            displaced_state = (
                self.state == DetectorState.PRE_ALERT
                and after_pre_alert
                and same_track
                and prior_motion_qualified
                and item.metrics.mass_displacement_px >= persistent_mass_px
                and item.metrics.pair_balance >= self.config.min_pair_balance
                and item.metrics.filamentarity <= self.config.max_filamentarity
                and (
                    not self._part_seed_masks
                    or item.metrics.part_seed_index is not None
                )
                and item.metrics.track_continuity >= 0.55
                and item.metrics.area_px > 0
                and time_seconds - item.time_seconds
                <= self.config.confirm_window_seconds
            )
            contact_loss_state = bool(
                self.state == DetectorState.PRE_ALERT
                and self._active_event is not None
                and self._active_event.trigger_type == "contact_loss"
                and after_pre_alert
                and same_track
                and item.metrics.part_seed_index is not None
                and item.metrics.seed_change_ratio
                >= self.config.contact_loss_min_seed_change_ratio
                and item.metrics.filamentarity <= self.config.max_filamentarity
                and item.metrics.track_continuity >= 0.55
                and item.metrics.area_px > 0
                and time_seconds - item.time_seconds
                <= self.config.confirm_window_seconds
            )
            if anchor_confirm or displaced_state or contact_loss_state:
                confirm_evidence.append(item)

        transition: str | None = None
        entered_pre_alert = False
        if (
            self.state == DetectorState.STABLE
            and pre_hit
            and (
                strong_pre_hit
                or mass_instability_pre_hit
                or contact_loss_pre_hit
                or len(pre_evidence) >= self.config.pre_hits
            )
        ):
            first = (
                evidence
                if strong_pre_hit or mass_instability_pre_hit or contact_loss_pre_hit
                else pre_evidence[0]
            )
            if contact_loss_pre_hit:
                trigger_type = "contact_loss"
                event_reason = "possible abrupt loss of bed contact; " + metrics.reason
            elif mass_instability_pre_hit:
                trigger_type = "mass_instability"
                event_reason = (
                    "possible mass instability before contact motion; " + metrics.reason
                )
            else:
                trigger_type = "coherent_translation"
                event_reason = metrics.reason
            route_score = (
                max(metrics.score, metrics.contact_loss_score)
                if trigger_type == "contact_loss"
                else metrics.score
            )
            self._active_event = EventRecord(
                event_id=len(self._events) + 1,
                track_id=metrics.track_id,
                trigger_type=trigger_type,
                pre_alert_frame=frame_index,
                pre_alert_time=time_seconds,
                first_evidence_frame=first.frame_index,
                first_evidence_time=first.time_seconds,
                pre_alert_reason=event_reason,
                max_area_px=metrics.area_px,
                max_displacement_px=metrics.displacement_px,
                max_displacement_mm=metrics.displacement_mm,
                max_score=route_score,
                last_evidence_frame=frame_index,
                last_evidence_time=time_seconds,
                reason=event_reason,
            )
            self.state = DetectorState.PRE_ALERT
            self._last_evidence_time = time_seconds
            transition = "pre_alert"
            entered_pre_alert = True

        if self._active_event is not None:
            event = self._active_event
            event.duration_seconds = max(0.0, time_seconds - event.pre_alert_time)
            if metrics.track_id == event.track_id:
                event.max_area_px = max(event.max_area_px, metrics.area_px)
                event.max_displacement_px = max(
                    event.max_displacement_px, metrics.displacement_px
                )
                if metrics.displacement_mm is not None:
                    event.max_displacement_mm = max(
                        event.max_displacement_mm or 0.0,
                        metrics.displacement_mm,
                    )
                route_score = (
                    max(metrics.score, metrics.contact_loss_score)
                    if event.trigger_type == "contact_loss"
                    else metrics.score
                )
                if route_score > event.max_score:
                    event.max_score = route_score
                    event.reason = metrics.reason

        if (
            self.state == DetectorState.PRE_ALERT
            and not entered_pre_alert
            and (
                strong_confirm_hit
                or (
                    confirm_hit
                    and (
                        self._active_event is None
                        or self._active_event.trigger_type != "contact_loss"
                        or time_seconds - self._active_event.pre_alert_time
                        >= self.config.contact_loss_confirm_seconds
                    )
                    and len(confirm_evidence)
                    >= (
                        self.config.contact_loss_confirm_hits
                        if self._active_event is not None
                        and self._active_event.trigger_type == "contact_loss"
                        else self.config.confirm_hits
                    )
                )
            )
        ):
            first_confirm = evidence if strong_confirm_hit else confirm_evidence[0]
            assert self._active_event is not None
            self._active_event.confirmed_frame = frame_index
            self._active_event.confirmed_time = time_seconds
            self._active_event.first_confirm_evidence_frame = first_confirm.frame_index
            self._active_event.first_confirm_evidence_time = first_confirm.time_seconds
            self._active_event.confirmed_reason = (
                "persistent loss of the original bed contact; "
                + first_confirm.metrics.reason
                if self._active_event.trigger_type == "contact_loss"
                else first_confirm.metrics.reason
            )
            self._active_event.status = "confirmed_shift"
            self._active_event.confirmed_latched = (
                self.config.latch_confirmed_until_reset
            )
            self.state = DetectorState.CONFIRMED_SHIFT
            transition = "confirmed_shift"

        evidence_present = bool(same_event_track and (pre_hit or confirm_hit))
        if self.state in (DetectorState.PRE_ALERT, DetectorState.CONFIRMED_SHIFT):
            if evidence_present:
                self._clear_count = 0
                self._last_evidence_time = time_seconds
                if self._active_event is not None:
                    self._active_event.last_evidence_frame = frame_index
                    self._active_event.last_evidence_time = time_seconds
                    self._active_event.evidence_duration_seconds = max(
                        0.0,
                        time_seconds - self._active_event.first_evidence_time,
                    )
            else:
                self._clear_count += 1
            evidence_age = (
                time_seconds - self._last_evidence_time
                if self._last_evidence_time is not None
                else float("inf")
            )
            if (
                self.state == DetectorState.CONFIRMED_SHIFT
                and self.config.latch_confirmed_until_reset
            ):
                # A confirmed physical shift is a job-level safety condition.
                # Evidence may disappear when the part leaves the ROI, but the
                # alert must remain latched until an explicit reset/new scene.
                self._clear_count = 0
            elif (
                self._clear_count >= self.config.clear_frames
                and evidence_age >= self.config.clear_seconds
            ):
                previous_state = self.state
                self._close_event(frame_index, time_seconds)
                self.state = DetectorState.COOLDOWN
                self._cooldown_started_at = time_seconds
                self._clear_count = 0
                self._pause_evidence_count = 0
                transition = (
                    "confirmed_shift_ended"
                    if previous_state == DetectorState.CONFIRMED_SHIFT
                    else "pre_alert_cleared"
                )
        return transition

    def _safety_decision(
        self, metrics: CandidateMetrics, health: VisionHealth
    ) -> SafetyDecision:
        assert self._working_shape is not None
        blockers: list[str] = []
        if self.state != DetectorState.CONFIRMED_SHIFT:
            blockers.append("shift is not confirmed")
        if not health.confirmation_allowed:
            blockers.append(f"vision is {health.status.value}")
        if metrics.score < self.config.pause_min_score:
            blockers.append(
                f"score {metrics.score:.2f}<{self.config.pause_min_score:.2f}"
            )
        pause_displacement = self.config.px(
            self.config.pause_min_displacement_px, self._working_shape
        )
        if metrics.displacement_px < pause_displacement:
            blockers.append(
                f"displacement {metrics.displacement_px:.2f}px"
                f"<{pause_displacement:.2f}px"
            )
        if metrics.rigid_points < self.config.pause_min_rigid_points:
            blockers.append(
                "insufficient rigid-pose points "
                f"{metrics.rigid_points}<{self.config.pause_min_rigid_points}"
            )
        elif metrics.rigid_inlier_ratio < self.config.pause_min_rigid_inlier_ratio:
            blockers.append(
                "rigid-pose inliers "
                f"{metrics.rigid_inlier_ratio:.2f}<"
                f"{self.config.pause_min_rigid_inlier_ratio:.2f}"
            )
        if (
            abs(metrics.rigid_scale - 1.0)
            > self.config.pause_max_rigid_scale_error
        ):
            blockers.append(
                "apparent scale change is inconsistent with bed-plane motion"
            )
        if (
            self._active_event is not None
            and metrics.track_id != self._active_event.track_id
        ):
            blockers.append("evidence belongs to a different object track")

        if blockers:
            self._pause_evidence_count = 0
        else:
            self._pause_evidence_count += 1
        eligible = self._pause_evidence_count >= self.config.pause_confirm_frames
        return SafetyDecision(
            auto_pause_eligible=eligible,
            evidence_frames=self._pause_evidence_count,
            blockers=tuple(blockers),
            reason=(
                "confirmed shift satisfies conservative pause policy"
                if eligible
                else "; ".join(blockers)
                or "waiting for additional high-confidence frames"
            ),
        )

    def _vector_to_mm(self, x: float, y: float, dx: float, dy: float) -> float | None:
        if self._metric_homography is None:
            return None
        points = np.asarray([[[x, y]], [[x + dx, y + dy]]], dtype=np.float32)
        world = cv2.perspectiveTransform(points, self._metric_homography)
        vector = world[1, 0] - world[0, 0]
        return float(np.linalg.norm(vector))

    def _update_part_seed(self, metrics: CandidateMetrics) -> None:
        if (
            self.state not in (DetectorState.PRE_ALERT, DetectorState.CONFIRMED_SHIFT)
            or metrics.part_seed_index is None
            or metrics.part_seed_index >= len(self._part_seed_masks)
            or metrics.anchor_coherence < self.config.min_anchor_coherence
            or self._working_shape is None
            or metrics.displacement_px
            < self.config.px(self.config.min_pre_anchor_shift_px, self._working_shape)
        ):
            return
        # Follow the part after a credible relative translation so subsequent
        # frames keep sampling its physical lower/contact region.
        matrix = np.float32(
            [
                [1.0, 0.0, metrics.displacement_dx],
                [0.0, 1.0, metrics.displacement_dy],
            ]
        )
        seed = self._part_seed_masks[metrics.part_seed_index]
        shifted = cv2.warpAffine(
            seed,
            matrix,
            (seed.shape[1], seed.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        assert self._roi is not None
        self._part_seed_masks[metrics.part_seed_index] = cv2.bitwise_and(
            shifted, self._roi
        )

    def _close_event(self, frame_index: int, time_seconds: float) -> None:
        if self._active_event is None:
            return
        self._active_event.end_frame = frame_index
        self._active_event.end_time = time_seconds
        self._active_event.duration_seconds = max(
            0.0, time_seconds - self._active_event.pre_alert_time
        )
        self._events.append(self._active_event)
        self._active_event = None
        self._last_evidence_time = None

    def _adapt_baseline(
        self,
        current: np.ndarray,
        candidate_mask: np.ndarray,
        metrics: CandidateMetrics,
        *,
        external_suspicion: bool | None,
    ) -> None:
        assert self._baseline_float is not None
        assert self._roi is not None
        assert self._working_shape is not None
        if external_suspicion is True or self._health.status != VisionStatus.HEALTHY:
            return
        if external_suspicion is False and self.state == DetectorState.STABLE:
            # The every-frame gate has explicitly declared this interval
            # quiet. Track the most recent trusted scene aggressively so
            # timelapse growth cannot accumulate into a false translation.
            cv2.accumulateWeighted(
                current.astype(np.float32),
                self._baseline_float,
                self.config.trusted_baseline_alpha,
                mask=self._roi,
            )
            return
        protection_kernel = self.config.kernel_px(21, self._working_shape)
        protected = cv2.dilate(
            candidate_mask,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (protection_kernel, protection_kernel)
            ),
        )
        adapt_mask = cv2.bitwise_and(self._roi, cv2.bitwise_not(protected))
        alpha = self.config.baseline_alpha
        if self.state in (DetectorState.PRE_ALERT, DetectorState.CONFIRMED_SHIFT):
            alpha *= 0.20
        cv2.accumulateWeighted(
            current.astype(np.float32),
            self._baseline_float,
            alpha,
            mask=adapt_mask,
        )
        if (
            self.state == DetectorState.STABLE
            and metrics.displacement_px
            < self.config.px(self.config.min_pre_anchor_shift_px, self._working_shape)
            and np.any(candidate_mask)
        ):
            cv2.accumulateWeighted(
                current.astype(np.float32),
                self._baseline_float,
                self.config.growth_baseline_alpha,
                mask=candidate_mask,
            )


def _photometric_align(
    current: np.ndarray,
    reference: np.ndarray,
    stable_mask: np.ndarray | None,
) -> np.ndarray:
    """Correct global light gain/offset in LAB without erasing local change."""

    if stable_mask is None or not np.any(stable_mask):
        return current
    current_lab = cv2.cvtColor(current, cv2.COLOR_BGR2LAB).astype(np.float32)
    reference_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
    mask = stable_mask > 0
    current_values = current_lab[:, :, 0][mask]
    reference_values = reference_lab[:, :, 0][mask]
    current_median = float(np.median(current_values))
    reference_median = float(np.median(reference_values))
    current_mad = float(np.median(np.abs(current_values - current_median)))
    reference_mad = float(np.median(np.abs(reference_values - reference_median)))
    gain = np.clip(
        (reference_mad + 4.0) / (current_mad + 4.0),
        0.82,
        1.22,
    )
    current_lab[:, :, 0] = np.clip(
        (current_lab[:, :, 0] - current_median) * gain + reference_median,
        0,
        255,
    )
    return cv2.cvtColor(current_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _gradient(gray: np.ndarray) -> np.ndarray:
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.clip(cv2.magnitude(x, y), 0, 255).astype(np.uint8)


def _distance_annulus(
    mask: np.ndarray,
    outer_kernel_size: int,
    inner_kernel_size: int,
) -> np.ndarray:
    """Approximate two large elliptical dilations with one linear-time pass."""

    outside = (mask == 0).astype(np.uint8)
    distance = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
    outer_radius = max(0.5, (outer_kernel_size - 1) / 2.0)
    inner_radius = max(0.5, (inner_kernel_size - 1) / 2.0)
    return np.where(
        (distance <= outer_radius) & (distance > inner_radius),
        255,
        0,
    ).astype(np.uint8)


def _sparse_rigid_pose(
    baseline: np.ndarray,
    current: np.ndarray,
    mask: np.ndarray,
    config: DetectorConfig,
) -> SparseRigidPose:
    field = _build_sparse_flow_field(
        baseline,
        current,
        mask,
        config,
        max_corners=config.sparse_max_corners,
    )
    return _pose_from_sparse_flow(field, mask, config)


def _build_sparse_flow_field(
    first: np.ndarray,
    second: np.ndarray,
    mask: np.ndarray,
    config: DetectorConfig,
    *,
    max_corners: int,
) -> SparseFlowField:
    """Track a shared feature field once, then reuse it for every candidate."""

    shape = first.shape[:2]
    empty = np.empty((0, 2), dtype=np.float32)
    min_distance = max(3, round(config.px(5.0, shape, minimum=3.0)))
    block_size = config.kernel_px(5, shape)
    window_size = config.kernel_px(25, shape, minimum=15)
    points = cv2.goodFeaturesToTrack(
        first,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=min_distance,
        mask=mask,
        blockSize=block_size,
    )
    if points is None or len(points) < 6:
        return SparseFlowField(empty, empty, shape)
    forward, status_forward, _ = cv2.calcOpticalFlowPyrLK(
        first,
        second,
        points,
        None,
        winSize=(window_size, window_size),
        maxLevel=3,
    )
    if forward is None:
        return SparseFlowField(empty, empty, shape)
    backward, status_backward, _ = cv2.calcOpticalFlowPyrLK(
        second,
        first,
        forward,
        None,
        winSize=(window_size, window_size),
        maxLevel=3,
    )
    if backward is None:
        return SparseFlowField(empty, empty, shape)
    fb_error = np.linalg.norm(points - backward, axis=2).reshape(-1)
    valid = (
        (status_forward.reshape(-1) > 0)
        & (status_backward.reshape(-1) > 0)
        & (fb_error <= config.px(config.sparse_fb_error, shape, minimum=0.75))
    )
    source = points.reshape(-1, 2)[valid]
    target = forward.reshape(-1, 2)[valid]
    return SparseFlowField(source, target, shape)


def _pose_from_sparse_flow(
    field: SparseFlowField,
    mask: np.ndarray,
    config: DetectorConfig,
) -> SparseRigidPose:
    if len(field.source) < 5:
        return SparseRigidPose()
    rounded = np.rint(field.source).astype(np.int32)
    rounded[:, 0] = np.clip(rounded[:, 0], 0, mask.shape[1] - 1)
    rounded[:, 1] = np.clip(rounded[:, 1], 0, mask.shape[0] - 1)
    selected = mask[rounded[:, 1], rounded[:, 0]] > 0
    source = field.source[selected]
    target = field.target[selected]
    vectors = target - source
    if len(vectors) < 5:
        return SparseRigidPose()
    median = np.median(vectors, axis=0)
    residual = np.linalg.norm(vectors - median, axis=1)
    mad = float(np.median(np.abs(residual - np.median(residual))))
    robust = residual <= max(
        config.px(1.5, field.shape, minimum=0.75),
        3.5 * mad,
    )
    inlier_vectors = vectors[robust]
    inlier_source = source[robust]
    inlier_target = target[robust]
    if len(inlier_vectors) < 4:
        return SparseRigidPose()
    median = np.median(inlier_vectors, axis=0)
    magnitudes = np.linalg.norm(inlier_vectors, axis=1)
    displacement = float(np.linalg.norm(median))
    coherence = float(
        np.clip(displacement / max(float(np.median(magnitudes)), 0.25), 0, 1)
    )
    coherence *= min(1.0, len(inlier_vectors) / 15.0)

    rotation_deg = 0.0
    scale = 1.0
    pose_inlier_ratio = 0.0
    reprojection_error = 0.0
    affine, pose_inliers = cv2.estimateAffinePartial2D(
        inlier_source,
        inlier_target,
        method=cv2.RANSAC,
        ransacReprojThreshold=config.px(
            config.ransac_reproj_threshold,
            field.shape,
            minimum=1.0,
        ),
        maxIters=2000,
        confidence=0.995,
        refineIters=10,
    )
    if affine is not None and pose_inliers is not None:
        pose_selected = pose_inliers.reshape(-1) > 0
        pose_inlier_ratio = float(np.mean(pose_selected))
        a, b = float(affine[0, 0]), float(affine[1, 0])
        scale = float(np.hypot(a, b))
        rotation_deg = float(np.degrees(np.arctan2(b, a)))
        if np.any(pose_selected):
            projected = cv2.transform(
                inlier_source.reshape(-1, 1, 2),
                affine,
            ).reshape(-1, 2)
            reprojection_error = float(
                np.median(
                    np.linalg.norm(
                        projected[pose_selected] - inlier_target[pose_selected],
                        axis=1,
                    )
                )
            )
    return SparseRigidPose(
        dx=float(median[0]),
        dy=float(median[1]),
        displacement=displacement,
        coherence=coherence,
        rotation_deg=rotation_deg,
        scale=scale,
        inlier_ratio=pose_inlier_ratio,
        reprojection_error=reprojection_error,
        points=len(inlier_vectors),
    )


def _sparse_translation(
    baseline: np.ndarray,
    current: np.ndarray,
    mask: np.ndarray,
    config: DetectorConfig,
) -> tuple[float, float, float, float]:
    """Compatibility wrapper for callers that only need translation."""

    pose = _sparse_rigid_pose(baseline, current, mask, config)
    return pose.dx, pose.dy, pose.displacement, pose.coherence


def _dense_motion(flow: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    vectors = flow[mask > 0]
    if len(vectors) < 20:
        return 0.0, 0.0
    magnitudes = np.linalg.norm(vectors, axis=1)
    moving = vectors[magnitudes >= np.percentile(magnitudes, 45)]
    if len(moving) < 10:
        return 0.0, 0.0
    median = np.median(moving, axis=0)
    motion = float(np.linalg.norm(median))
    coherence = float(
        np.clip(
            motion / max(float(np.median(np.linalg.norm(moving, axis=1))), 0.25),
            0,
            1,
        )
    )
    return motion, coherence


def _dense_flow(previous: np.ndarray, current: np.ndarray, scale: float) -> np.ndarray:
    if scale < 0.999:
        width = max(32, round(previous.shape[1] * scale))
        height = max(24, round(previous.shape[0] * scale))
        previous_work = cv2.resize(
            previous, (width, height), interpolation=cv2.INTER_AREA
        )
        current_work = cv2.resize(
            current, (width, height), interpolation=cv2.INTER_AREA
        )
    else:
        previous_work = previous
        current_work = current
        scale = 1.0
    flow = cv2.calcOpticalFlowFarneback(
        previous_work,
        current_work,
        None,
        0.5,
        3,
        17,
        3,
        5,
        1.2,
        0,
    )
    if scale < 0.999:
        flow = cv2.resize(
            flow,
            (previous.shape[1], previous.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        flow /= scale
    return flow


def _paired_change_balance(
    baseline: np.ndarray,
    current: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> float:
    baseline_gray = cv2.cvtColor(baseline, cv2.COLOR_BGR2GRAY).astype(np.int16)
    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY).astype(np.int16)
    signed = current_gray - baseline_gray
    selected = mask > 0
    positive = int(np.count_nonzero((signed >= threshold) & selected))
    negative = int(np.count_nonzero((signed <= -threshold) & selected))

    # Color displacement may keep luminance constant, so include Lab chroma signs.
    base_lab = cv2.cvtColor(baseline, cv2.COLOR_BGR2LAB).astype(np.int16)
    current_lab = cv2.cvtColor(current, cv2.COLOR_BGR2LAB).astype(np.int16)
    chroma_delta = current_lab[:, :, 1:] - base_lab[:, :, 1:]
    chroma = np.max(np.abs(chroma_delta), axis=2)
    chroma_changed = int(np.count_nonzero((chroma >= threshold * 0.8) & selected))
    smaller = min(positive, negative) + chroma_changed // 3
    larger = max(positive, negative) + chroma_changed // 3
    return float(smaller / max(1, larger))


def _diff_overlay(
    frame: np.ndarray,
    diff_mask: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
) -> np.ndarray:
    overlay = frame.copy()
    red = np.zeros_like(frame)
    red[:, :, 2] = 255
    selected = diff_mask > 0
    if np.any(selected):
        blended = (
            frame[selected].astype(np.float32) * 0.35
            + red[selected].astype(np.float32) * 0.65
        )
        overlay[selected] = np.clip(blended, 0, 255).astype(np.uint8)
    if bbox:
        x, y, width, height = bbox
        cv2.rectangle(overlay, (x, y), (x + width, y + height), (0, 255, 255), 2)
    return overlay


def _flow_overlay(
    frame: np.ndarray,
    flow: np.ndarray,
    step: int,
    bbox: tuple[int, int, int, int] | None,
) -> np.ndarray:
    overlay = frame.copy()
    height, width = frame.shape[:2]
    for y in range(step // 2, height, step):
        for x in range(step // 2, width, step):
            dx, dy = flow[y, x]
            if float(np.hypot(dx, dy)) < 0.6:
                continue
            cv2.arrowedLine(
                overlay,
                (x, y),
                (round(x + dx * 2.0), round(y + dy * 2.0)),
                (255, 220, 0),
                1,
                tipLength=0.3,
            )
    if bbox:
        x, y, box_width, box_height = bbox
        cv2.rectangle(
            overlay, (x, y), (x + box_width, y + box_height), (0, 255, 255), 2
        )
    return overlay


def _final_overlay(
    frame: np.ndarray,
    metrics: CandidateMetrics,
    state: DetectorState,
    transition: str | None,
    event: EventRecord | None,
    registration: RegistrationResult,
    health: VisionHealth,
    alert_armed: bool,
    safety: SafetyDecision,
    frame_index: int,
    time_seconds: float,
) -> np.ndarray:
    overlay = frame.copy()
    color = {
        DetectorState.CONFIRMED_SHIFT: (0, 0, 255),
        DetectorState.PRE_ALERT: (0, 165, 255),
    }.get(state, (0, 200, 0))
    if metrics.bbox:
        x, y, width, height = metrics.bbox
        cv2.rectangle(overlay, (x, y), (x + width, y + height), color, 3)
        cv2.drawContours(
            overlay,
            [
                np.array(
                    [
                        [[x, y]],
                        [[x + width, y]],
                        [[x + width, y + height]],
                        [[x, y + height]],
                    ]
                )
            ],
            -1,
            color,
            1,
        )
    lines = [
        f"{state.value} track={metrics.track_id} transition={transition or '-'}",
        (
            f"instant score={metrics.score:.2f} "
            f"anchor={metrics.displacement_px:.2f}px "
            f"mass={metrics.mass_displacement_px:.2f}px"
            + (
                f" shift={metrics.displacement_mm:.2f}mm"
                if metrics.displacement_mm is not None
                else ""
            )
        ),
    ]
    if event is not None:
        evidence_frame = (
            event.first_confirm_evidence_frame
            if event.status == "confirmed_shift"
            else event.first_evidence_frame
        )
        lines.append(
            f"event route={event.trigger_type} max_score={event.max_score:.2f} "
            f"max_shift={event.max_displacement_px:.2f}px "
            f"evidence_frame={evidence_frame}"
        )
    lines.extend(
        [
            f"frame={frame_index} t={time_seconds:.3f}s area={metrics.area_px}px",
            (
                f"vision={health.status.value} q={health.quality:.2f} "
                f"registration={registration.method} err={registration.error:.1f} "
                f"armed={'yes' if alert_armed else 'no'}"
            ),
            (
                "auto-pause=eligible"
                if safety.auto_pause_eligible
                else f"auto-pause=blocked ({len(safety.blockers)})"
            ),
        ]
    )
    for index, line in enumerate(lines):
        y = 28 + index * 25
        cv2.putText(
            overlay,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return overlay


def _validate_frame(frame: np.ndarray, frame_index: int, time_seconds: float) -> None:
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("frame must be a non-empty numpy array")
    if frame.dtype != np.uint8:
        raise ValueError("frame must use uint8 pixels")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a BGR image with shape HxWx3")
    if frame_index < 0:
        raise ValueError("frame_index cannot be negative")
    if not np.isfinite(time_seconds) or time_seconds < 0:
        raise ValueError("time_seconds must be finite and non-negative")


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return float(value >= high)
    return _clamp((value - low) / (high - low))


def _union_bbox(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left = min(ax, bx)
    top = min(ay, by)
    right = max(ax + aw, bx + bw)
    bottom = max(ay + ah, by + bh)
    return left, top, right - left, bottom - top


def _clamp(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))
