from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import cv2
import numpy as np

from .config import DetectorConfig
from .masks import MaskSpec
from .stabilization import BedStabilizer, RegistrationResult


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
    raw_anchor_motion_px: float = 0.0
    local_bed_motion_px: float = 0.0
    mass_displacement_px: float = 0.0
    anchor_coherence: float = 0.0
    previous_motion_px: float = 0.0
    flow_coherence: float = 0.0
    pair_balance: float = 0.0
    solidity: float = 0.0
    extent: float = 0.0
    score: float = 0.0
    reason: str = ""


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
    pre_alert_frame: int
    pre_alert_time: float
    first_evidence_frame: int
    first_evidence_time: float
    confirmed_frame: int | None = None
    confirmed_time: float | None = None
    first_confirm_evidence_frame: int | None = None
    first_confirm_evidence_time: float | None = None
    end_frame: int | None = None
    end_time: float | None = None
    duration_seconds: float = 0.0
    max_area_px: int = 0
    max_displacement_px: float = 0.0
    max_score: float = 0.0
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
    registration: RegistrationResult
    metrics: CandidateMetrics
    current: np.ndarray
    baseline: np.ndarray
    previous: np.ndarray
    diff_mask: np.ndarray
    diff_overlay: np.ndarray
    flow_overlay: np.ndarray
    final_overlay: np.ndarray
    event: EventRecord | None


class PieceShiftDetector:
    """Detect coherent, persistent part translation relative to the print bed."""

    def __init__(
        self,
        config: DetectorConfig | None = None,
        mask_spec: MaskSpec | None = None,
    ) -> None:
        self.config = config or DetectorConfig()
        self.mask_spec = mask_spec or MaskSpec()
        self.state = DetectorState.WARMUP
        self._stabilizer: BedStabilizer | None = None
        self._roi: np.ndarray | None = None
        self._registration_mask: np.ndarray | None = None
        self._ignore_mask: np.ndarray | None = None
        self._warmup: list[np.ndarray] = []
        self._baseline_float: np.ndarray | None = None
        self._previous: np.ndarray | None = None
        self._history: deque[FrameEvidence] = deque(
            maxlen=max(self.config.pre_window, self.config.confirm_window)
        )
        self._events: list[EventRecord] = []
        self._active_event: EventRecord | None = None
        self._clear_count = 0
        self._cooldown_count = 0
        self._registration_failures = 0
        self._scene_resets = 0

    @property
    def events(self) -> list[EventRecord]:
        return list(self._events)

    @property
    def ready(self) -> bool:
        return self._baseline_float is not None

    @property
    def scene_resets(self) -> int:
        return self._scene_resets

    def process(
        self, frame: np.ndarray, frame_index: int, time_seconds: float
    ) -> DetectionResult | None:
        frame = self._resize(frame)
        if self._stabilizer is None:
            self._initialize(frame)

        assert self._stabilizer is not None
        registration = self._stabilizer.align(frame)
        current = registration.frame

        if registration.ok:
            self._registration_failures = 0
        else:
            self._registration_failures += 1
            if self._registration_failures >= self.config.scene_reset_failures:
                self._begin_scene_warmup(frame, frame_index, time_seconds)
                return None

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
                    median, self._registration_mask, self.config
                )
                self.state = DetectorState.STABLE
            return None

        assert self._baseline_float is not None
        assert self._previous is not None
        assert self._roi is not None
        baseline = np.clip(self._baseline_float, 0, 255).astype(np.uint8)
        previous = self._previous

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
        flow = cv2.calcOpticalFlowFarneback(
            cv2.cvtColor(normalized_previous, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(normalized_current, cv2.COLOR_BGR2GRAY),
            None,
            0.5,
            3,
            19,
            3,
            5,
            1.2,
            0,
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
        )
        transition = self._update_state(
            metrics, frame_index, time_seconds, registration.ok
        )
        event_for_result = self._active_event
        if transition in ("confirmed_shift_ended", "pre_alert_cleared") and self._events:
            event_for_result = self._events[-1]
        self._adapt_baseline(normalized_current, candidate_mask, metrics)
        self._previous = current.copy()

        diff_overlay = _diff_overlay(current, diff_mask, metrics.bbox)
        flow_overlay = _flow_overlay(
            current, flow, self.config.flow_grid_step, metrics.bbox
        )
        final_overlay = _final_overlay(
            current,
            metrics,
            self.state,
            registration,
            frame_index,
            time_seconds,
        )
        return DetectionResult(
            frame_index=frame_index,
            time_seconds=time_seconds,
            state=self.state,
            transition=transition,
            registration=registration,
            metrics=metrics,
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
        self._stabilizer = BedStabilizer(
            frame, self._registration_mask, self.config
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
        self._registration_failures = 0
        self._scene_resets += 1
        self.state = DetectorState.WARMUP
        assert self._registration_mask is not None
        self._stabilizer = BedStabilizer(
            frame, self._registration_mask, self.config
        )
        self._warmup.append(frame.copy())

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        self._source_width = frame.shape[1]
        if self.config.max_width <= 0 or frame.shape[1] <= self.config.max_width:
            return frame
        scale = self.config.max_width / frame.shape[1]
        return cv2.resize(
            frame,
            (self.config.max_width, round(frame.shape[0] * scale)),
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

        kernel_size = max(3, self.config.morphology_kernel | 1)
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
    ) -> tuple[CandidateMetrics, np.ndarray]:
        assert self._roi is not None
        roi_area = max(1, int(np.count_nonzero(self._roi)))
        min_area = max(
            self.config.min_changed_area_px,
            round(roi_area * self.config.min_changed_area_ratio),
        )
        max_area = round(roi_area * self.config.max_changed_area_ratio)
        contours, _ = cv2.findContours(
            diff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best = CandidateMetrics(reason="no object-like persistent change")
        best_mask = np.zeros_like(diff_mask)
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
            dilation = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.config.morphology_kernel * 3,) * 2,
            )
            support = cv2.dilate(component, dilation)
            support = cv2.bitwise_and(support, self._roi)

            _, _, mass_displacement, _ = _sparse_translation(
                cv2.cvtColor(baseline, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(current, cv2.COLOR_BGR2GRAY),
                support,
                self.config,
            )
            anchor_start = y + round(
                height * (1.0 - self.config.anchor_band_ratio)
            )
            anchor = cv2.bitwise_and(
                support,
                cv2.dilate(
                    previous_mask,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                ),
            )
            anchor[:anchor_start, :] = 0
            anchor = cv2.bitwise_and(anchor, self._roi)
            raw_dx, raw_dy, raw_anchor_motion, anchor_coherence = _sparse_translation(
                cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(current, cv2.COLOR_BGR2GRAY),
                anchor,
                self.config,
            )
            outer = cv2.dilate(
                component,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101)),
            )
            inner = cv2.dilate(
                component,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
            )
            local_bed = cv2.bitwise_and(outer, cv2.bitwise_not(inner))
            local_bed = cv2.bitwise_and(local_bed, self._roi)
            changed_union = cv2.bitwise_or(diff_mask, previous_mask)
            local_bed = cv2.bitwise_and(
                local_bed,
                cv2.bitwise_not(
                    cv2.dilate(
                        changed_union,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                    )
                ),
            )
            bed_dx, bed_dy, local_bed_motion, _ = _sparse_translation(
                cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(current, cv2.COLOR_BGR2GRAY),
                local_bed,
                self.config,
            )
            dx = raw_dx - bed_dx
            dy = raw_dy - bed_dy
            displacement = float(np.hypot(dx, dy))
            previous_motion, dense_coherence = _dense_motion(
                flow, cv2.bitwise_and(support, previous_mask)
            )
            coherence = max(anchor_coherence, dense_coherence)
            pair_balance = _paired_change_balance(
                baseline, current, support, self.config.min_diff_threshold
            )
            changed_mean = float(diff_score[component > 0].mean())
            area_ratio = area / roi_area

            area_score = _clamp(area / max(1.0, min_area * 4.0))
            displacement_score = _ramp(
                displacement,
                self.config.min_pre_anchor_shift_px,
                self.config.min_confirm_anchor_shift_px * 1.7,
            )
            mass_displacement_score = _ramp(
                mass_displacement,
                self.config.min_pre_shift_px,
                self.config.min_confirm_shift_px * 2.0,
            )
            motion_score = _ramp(
                previous_motion,
                self.config.min_previous_motion_px,
                self.config.min_confirm_shift_px,
            )
            coherence_score = _ramp(
                coherence, self.config.min_flow_coherence, 0.92
            )
            pair_score = _ramp(pair_balance, self.config.min_pair_balance, 0.82)
            object_score = 0.55 * _clamp(solidity) + 0.45 * _clamp(extent / 0.65)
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
            if displacement < self.config.min_pre_anchor_shift_px:
                gates.append("bed-contact anchor stayed fixed")
            if anchor_coherence < self.config.min_anchor_coherence:
                gates.append("bed-contact motion not coherent")
            if pair_balance < self.config.min_pair_balance:
                gates.append("no paired vacated/occupied mass")
            if coherence < self.config.min_flow_coherence:
                gates.append("motion not coherent")
            if previous_motion < self.config.min_previous_motion_px and displacement < (
                self.config.min_confirm_shift_px
            ):
                gates.append("no immediate or accumulated motion")
            if gates:
                score *= 0.42

            reasons = [
                f"bed-contact displacement {displacement:.2f}px",
                f"raw anchor {raw_anchor_motion:.2f}px",
                f"local bed {local_bed_motion:.2f}px",
                f"whole-mass displacement {mass_displacement:.2f}px",
                f"paired-change balance {pair_balance:.2f}",
                f"anchor coherence {anchor_coherence:.2f}",
            ]
            if gates:
                reasons.append("gated: " + "; ".join(gates))
            candidate = CandidateMetrics(
                bbox=(x, y, width, height),
                area_px=area,
                area_ratio=area_ratio,
                changed_mean=changed_mean,
                displacement_dx=dx,
                displacement_dy=dy,
                displacement_px=displacement,
                raw_anchor_motion_px=raw_anchor_motion,
                local_bed_motion_px=local_bed_motion,
                mass_displacement_px=mass_displacement,
                anchor_coherence=anchor_coherence,
                previous_motion_px=previous_motion,
                flow_coherence=coherence,
                pair_balance=pair_balance,
                solidity=solidity,
                extent=extent,
                score=float(_clamp(score)),
                reason=", ".join(reasons),
            )
            if candidate.score > best.score:
                best = candidate
                best_mask = component
        return best, best_mask

    def _update_state(
        self,
        metrics: CandidateMetrics,
        frame_index: int,
        time_seconds: float,
        registration_ok: bool,
    ) -> str | None:
        evidence = FrameEvidence(
            frame_index=frame_index,
            time_seconds=time_seconds,
            score=metrics.score,
            displacement_px=metrics.displacement_px,
            metrics=metrics,
        )
        self._history.append(evidence)

        registration_allowed = (
            registration_ok
            or self._registration_failures <= self.config.registration_failure_grace
        )
        normal_pre_hit = bool(
            registration_allowed
            and metrics.score >= self.config.pre_alert_score
            and metrics.displacement_px >= self.config.min_pre_anchor_shift_px
            and metrics.anchor_coherence >= self.config.min_anchor_coherence
        )
        bbox_height_ratio = 0.0
        if metrics.bbox is not None:
            _, _, bbox_width, bbox_height = metrics.bbox
            bbox_height_ratio = bbox_height / max(1, bbox_width)
        strong_pre_hit = bool(
            registration_ok
            and metrics.score >= self.config.pre_alert_score
            and metrics.displacement_px >= self.config.strong_pre_residual_px
            and metrics.raw_anchor_motion_px
            >= self.config.strong_pre_raw_anchor_px
            and metrics.mass_displacement_px >= self.config.min_confirm_shift_px
            and metrics.anchor_coherence >= self.config.min_anchor_coherence
            and metrics.pair_balance >= self.config.min_pair_balance
            and bbox_height_ratio
            >= self.config.strong_pre_min_bbox_height_ratio
        )
        pre_hit = normal_pre_hit or strong_pre_hit
        normal_confirm_hit = bool(
            registration_ok
            and metrics.score >= self.config.confirmed_score
            and metrics.displacement_px >= self.config.min_confirm_anchor_shift_px
            and metrics.anchor_coherence >= self.config.min_anchor_coherence
        )
        strong_confirm_hit = bool(
            normal_confirm_hit
            and metrics.displacement_px >= self.config.strong_confirm_residual_px
            and metrics.raw_anchor_motion_px
            >= self.config.strong_confirm_residual_px
            and metrics.pair_balance >= self.config.min_pair_balance
        )
        persistent_shift_hit = bool(
            registration_ok
            and self.state == DetectorState.PRE_ALERT
            and metrics.mass_displacement_px
            >= self.config.persistent_confirm_mass_px
            and metrics.pair_balance >= self.config.min_pair_balance
            and metrics.area_px > 0
        )
        confirm_hit = normal_confirm_hit or persistent_shift_hit

        if self.state == DetectorState.COOLDOWN:
            self._cooldown_count += 1
            if self._cooldown_count >= self.config.cooldown_frames:
                self.state = DetectorState.STABLE
                self._cooldown_count = 0
                self._history.clear()
            return None

        pre_evidence = [
            item
            for item in list(self._history)[-self.config.pre_window :]
            if item.score >= self.config.pre_alert_score
            and item.displacement_px >= self.config.min_pre_anchor_shift_px
            and item.metrics.anchor_coherence >= self.config.min_anchor_coherence
        ]
        confirm_evidence = []
        for item in list(self._history)[-self.config.confirm_window :]:
            after_pre_alert = bool(
                self._active_event is not None
                and item.frame_index > self._active_event.pre_alert_frame
            )
            anchor_confirm = (
                after_pre_alert
                and item.score >= self.config.confirmed_score
                and item.displacement_px >= self.config.min_confirm_anchor_shift_px
                and item.metrics.anchor_coherence >= self.config.min_anchor_coherence
            )
            displaced_state = (
                self.state == DetectorState.PRE_ALERT
                and after_pre_alert
                and item.metrics.mass_displacement_px
                >= self.config.persistent_confirm_mass_px
                and item.metrics.pair_balance >= self.config.min_pair_balance
                and item.metrics.area_px > 0
            )
            if anchor_confirm or displaced_state:
                confirm_evidence.append(item)

        transition: str | None = None
        entered_pre_alert = False
        if self.state == DetectorState.STABLE and pre_hit:
            if strong_pre_hit or len(pre_evidence) >= self.config.pre_hits:
                first = evidence if strong_pre_hit else pre_evidence[0]
                self._active_event = EventRecord(
                    event_id=len(self._events) + 1,
                    pre_alert_frame=frame_index,
                    pre_alert_time=time_seconds,
                    first_evidence_frame=first.frame_index,
                    first_evidence_time=first.time_seconds,
                    max_area_px=metrics.area_px,
                    max_displacement_px=metrics.displacement_px,
                    max_score=metrics.score,
                    reason=metrics.reason,
                )
                self.state = DetectorState.PRE_ALERT
                transition = "pre_alert"
                entered_pre_alert = True

        if self._active_event is not None:
            event = self._active_event
            event.max_area_px = max(event.max_area_px, metrics.area_px)
            event.max_displacement_px = max(
                event.max_displacement_px, metrics.displacement_px
            )
            if metrics.score >= event.max_score:
                event.max_score = metrics.score
                event.reason = metrics.reason
            event.duration_seconds = max(0.0, time_seconds - event.pre_alert_time)

        if self.state == DetectorState.PRE_ALERT and not entered_pre_alert:
            if strong_confirm_hit or (
                confirm_hit and len(confirm_evidence) >= self.config.confirm_hits
            ):
                first_confirm = evidence if strong_confirm_hit else confirm_evidence[0]
                assert self._active_event is not None
                self._active_event.confirmed_frame = frame_index
                self._active_event.confirmed_time = time_seconds
                self._active_event.first_confirm_evidence_frame = (
                    first_confirm.frame_index
                )
                self._active_event.first_confirm_evidence_time = (
                    first_confirm.time_seconds
                )
                self._active_event.status = "confirmed_shift"
                self.state = DetectorState.CONFIRMED_SHIFT
                transition = "confirmed_shift"

        evidence_present = pre_hit or confirm_hit
        if self.state in (DetectorState.PRE_ALERT, DetectorState.CONFIRMED_SHIFT):
            self._clear_count = 0 if evidence_present else self._clear_count + 1
            if self._clear_count >= self.config.clear_frames:
                previous_state = self.state
                self._close_event(frame_index, time_seconds)
                self.state = DetectorState.COOLDOWN
                self._clear_count = 0
                transition = (
                    "confirmed_shift_ended"
                    if previous_state == DetectorState.CONFIRMED_SHIFT
                    else "pre_alert_cleared"
                )
        return transition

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

    def _adapt_baseline(
        self,
        current: np.ndarray,
        candidate_mask: np.ndarray,
        metrics: CandidateMetrics,
    ) -> None:
        assert self._baseline_float is not None
        assert self._roi is not None
        protected = cv2.dilate(
            candidate_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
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
            and metrics.displacement_px < self.config.min_pre_anchor_shift_px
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


def _sparse_translation(
    baseline: np.ndarray,
    current: np.ndarray,
    mask: np.ndarray,
    config: DetectorConfig,
) -> tuple[float, float, float, float]:
    points = cv2.goodFeaturesToTrack(
        baseline,
        maxCorners=config.sparse_max_corners,
        qualityLevel=0.01,
        minDistance=5,
        mask=mask,
        blockSize=5,
    )
    if points is None or len(points) < 6:
        return 0.0, 0.0, 0.0, 0.0
    forward, status_forward, _ = cv2.calcOpticalFlowPyrLK(
        baseline, current, points, None, winSize=(25, 25), maxLevel=3
    )
    if forward is None:
        return 0.0, 0.0, 0.0, 0.0
    backward, status_backward, _ = cv2.calcOpticalFlowPyrLK(
        current, baseline, forward, None, winSize=(25, 25), maxLevel=3
    )
    if backward is None:
        return 0.0, 0.0, 0.0, 0.0
    fb_error = np.linalg.norm(points - backward, axis=2).reshape(-1)
    valid = (
        (status_forward.reshape(-1) > 0)
        & (status_backward.reshape(-1) > 0)
        & (fb_error <= config.sparse_fb_error)
    )
    vectors = (forward - points).reshape(-1, 2)[valid]
    if len(vectors) < 5:
        return 0.0, 0.0, 0.0, 0.0
    median = np.median(vectors, axis=0)
    residual = np.linalg.norm(vectors - median, axis=1)
    mad = float(np.median(np.abs(residual - np.median(residual))))
    inliers = vectors[residual <= max(1.5, 3.5 * mad)]
    if len(inliers) < 4:
        return 0.0, 0.0, 0.0, 0.0
    median = np.median(inliers, axis=0)
    magnitudes = np.linalg.norm(inliers, axis=1)
    displacement = float(np.linalg.norm(median))
    coherence = float(
        np.clip(displacement / max(float(np.median(magnitudes)), 0.25), 0, 1)
    )
    coherence *= min(1.0, len(inliers) / 15.0)
    return float(median[0]), float(median[1]), displacement, coherence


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
    registration: RegistrationResult,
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
            [np.array([[[x, y]], [[x + width, y]], [[x + width, y + height]], [[x, y + height]]])],
            -1,
            color,
            1,
        )
    lines = [
        f"{state.value} score={metrics.score:.2f} shift={metrics.displacement_px:.2f}px",
        f"frame={frame_index} t={time_seconds:.3f}s area={metrics.area_px}px",
        f"registration={registration.method} ok={registration.ok} err={registration.error:.1f}",
    ]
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


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return float(value >= high)
    return _clamp((value - low) / (high - low))


def _clamp(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))
