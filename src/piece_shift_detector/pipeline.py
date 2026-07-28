from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from math import hypot
from time import perf_counter

import cv2
import numpy as np

from .config import DetectorConfig
from .detector import DetectionResult, DetectorState, PieceShiftDetector
from .masks import MaskSpec


class AnalysisMode(str, Enum):
    WARMUP = "warmup"
    NORMAL = "normal"
    BURST = "burst"


@dataclass(slots=True, frozen=True)
class GateMetrics:
    warmed: bool
    suspect: bool
    strong: bool
    scene_change: bool
    score: float
    threshold: float
    changed_ratio: float
    largest_component_ratio: float
    difference_p95: float
    global_motion_px: float
    phase_response: float
    reason: str


@dataclass(slots=True)
class PipelineResult:
    frame_index: int
    time_seconds: float
    mode: AnalysisMode
    gate: GateMetrics
    analyzed: bool
    detection: DetectionResult | None


@dataclass(slots=True)
class PipelineStats:
    input_frames: int = 0
    analyzed_frames: int = 0
    warmup_analysis_frames: int = 0
    normal_analysis_frames: int = 0
    burst_analysis_frames: int = 0
    gate_suspect_frames: int = 0
    gate_strong_frames: int = 0
    gate_scene_changes: int = 0
    gate_compute_seconds: float = 0.0
    analysis_compute_seconds: float = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return {
            "input_frames": self.input_frames,
            "analyzed_frames": self.analyzed_frames,
            "warmup_analysis_frames": self.warmup_analysis_frames,
            "normal_analysis_frames": self.normal_analysis_frames,
            "burst_analysis_frames": self.burst_analysis_frames,
            "gate_suspect_frames": self.gate_suspect_frames,
            "gate_strong_frames": self.gate_strong_frames,
            "gate_scene_changes": self.gate_scene_changes,
            "gate_compute_seconds": self.gate_compute_seconds,
            "analysis_compute_seconds": self.analysis_compute_seconds,
            "gate_compute_fps": (
                self.input_frames / self.gate_compute_seconds
                if self.gate_compute_seconds > 0
                else 0.0
            ),
            "analysis_compute_fps": (
                self.analyzed_frames / self.analysis_compute_seconds
                if self.analysis_compute_seconds > 0
                else 0.0
            ),
        }


class FastMotionGate:
    """Low-cost, non-decision gate evaluated on every input frame.

    It compensates global translation and illumination on a small image. A gate
    hit only increases the expensive detector cadence; it can never emit
    ``pre_alert`` or ``confirmed_shift`` by itself.
    """

    def __init__(
        self,
        config: DetectorConfig,
        mask_spec: MaskSpec | None = None,
    ) -> None:
        self.config = config
        self.mask_spec = mask_spec or MaskSpec()
        self._previous: np.ndarray | None = None
        self._roi: np.ndarray | None = None
        self._registration: np.ndarray | None = None
        self._source_width = 0
        self._noise_scores: deque[float] = deque(maxlen=self.config.gate_noise_window)
        self._hits: deque[bool] = deque(maxlen=self.config.gate_window)

    def reset(self) -> None:
        self._previous = None
        self._hits.clear()

    def process(self, frame: np.ndarray) -> GateMetrics:
        small = self._resize(frame)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self._roi is None or self._registration is None:
            self._initialize(small)
        assert self._roi is not None
        assert self._registration is not None

        if self._previous is None:
            self._previous = gray
            return GateMetrics(
                warmed=False,
                suspect=False,
                strong=False,
                scene_change=False,
                score=0.0,
                threshold=self.config.gate_score_threshold,
                changed_ratio=0.0,
                largest_component_ratio=0.0,
                difference_p95=0.0,
                global_motion_px=0.0,
                phase_response=0.0,
                reason="gate warmup",
            )

        previous = self._previous
        current = _match_luminance(gray, previous, self._registration)
        aligned, dx, dy, response = _align_translation(
            current, previous, self._registration
        )
        intensity = cv2.absdiff(aligned, previous).astype(np.float32)
        previous_edges = cv2.Laplacian(previous, cv2.CV_32F, ksize=3)
        current_edges = cv2.Laplacian(aligned, cv2.CV_32F, ksize=3)
        edge_delta = np.abs(current_edges - previous_edges)
        difference = 0.72 * intensity + 0.28 * np.clip(edge_delta, 0, 255)

        noise = difference[self._registration > 0]
        median = float(np.median(noise)) if noise.size else 0.0
        mad = float(np.median(np.abs(noise - median))) if noise.size else 0.0
        pixel_threshold = max(
            self.config.gate_min_diff_threshold,
            median + self.config.gate_diff_mad_multiplier * max(1.0, mad),
        )
        changed = np.where(difference >= pixel_threshold, 255, 0).astype(np.uint8)
        changed = cv2.bitwise_and(changed, self._roi)
        changed = cv2.morphologyEx(
            changed,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )

        roi_area = max(1, int(np.count_nonzero(self._roi)))
        changed_ratio = float(np.count_nonzero(changed) / roi_area)
        roi_values = difference[self._roi > 0]
        p95 = float(np.percentile(roi_values, 95)) if roi_values.size else 0.0
        contours, _ = cv2.findContours(
            changed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        largest = (
            max((cv2.contourArea(contour) for contour in contours), default=0.0)
            / roi_area
        )

        ratio_score = _ramp(
            changed_ratio,
            self.config.gate_min_changed_ratio,
            min(0.035, self.config.gate_max_changed_ratio),
        )
        component_score = _ramp(
            float(largest),
            self.config.gate_min_changed_ratio * 0.45,
            0.018,
        )
        strength_score = _ramp(
            p95,
            pixel_threshold * 0.75,
            max(42.0, pixel_threshold * 2.8),
        )
        score = float(
            np.clip(
                0.42 * ratio_score + 0.32 * component_score + 0.26 * strength_score,
                0,
                1,
            )
        )
        scene_change = bool(changed_ratio >= self.config.gate_scene_change_ratio)
        if (
            not scene_change
            and score < self.config.gate_score_threshold
            and changed_ratio < self.config.gate_max_changed_ratio
        ):
            self._noise_scores.append(score)
        adaptive = (
            float(
                np.quantile(
                    np.asarray(self._noise_scores, dtype=np.float32),
                    self.config.gate_adaptive_quantile,
                )
            )
            + self.config.gate_adaptive_margin
            if len(self._noise_scores) >= 24
            else 0.0
        )
        threshold = min(
            self.config.gate_strong_score,
            max(self.config.gate_score_threshold, adaptive),
        )
        hit = bool(
            not scene_change
            and self.config.gate_min_changed_ratio
            <= changed_ratio
            <= self.config.gate_max_changed_ratio
            and score >= threshold
        )
        strong = bool(hit and score >= self.config.gate_strong_score)
        self._hits.append(hit)
        suspect = bool(
            strong
            or (
                hit
                and sum(self._hits) >= self.config.gate_hits
                and len(self._hits) >= self.config.gate_hits
            )
        )
        self._previous = gray
        reason_parts = [
            f"score {score:.2f}/{threshold:.2f}",
            f"changed {changed_ratio:.4f}",
            f"largest {largest:.4f}",
            f"p95 {p95:.1f}",
        ]
        if scene_change:
            reason_parts.append("scene change")
        elif suspect:
            reason_parts.append("burst requested")
        return GateMetrics(
            warmed=True,
            suspect=suspect,
            strong=strong,
            scene_change=scene_change,
            score=score,
            threshold=threshold,
            changed_ratio=changed_ratio,
            largest_component_ratio=float(largest),
            difference_p95=p95,
            global_motion_px=hypot(dx, dy),
            phase_response=response,
            reason=", ".join(reason_parts),
        )

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        self._source_width = frame.shape[1]
        if frame.shape[1] <= self.config.gate_max_width:
            return frame
        scale = self.config.gate_max_width / frame.shape[1]
        return cv2.resize(
            frame,
            (
                self.config.gate_max_width,
                max(1, round(frame.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )

    def _initialize(self, frame: np.ndarray) -> None:
        scale = frame.shape[1] / max(1, self._source_width)
        spec = self.mask_spec.scaled(scale)
        self._roi, self._registration, _ = spec.build(
            frame.shape[:2],
            margin_ratio=self.config.roi_margin_ratio,
            registration_band_ratio=self.config.registration_band_ratio,
        )


class AdaptiveShiftPipeline:
    """Run the heavy detector sparsely, then burst when the gate is suspicious."""

    def __init__(
        self,
        detector: PieceShiftDetector,
        *,
        config: DetectorConfig | None = None,
        mask_spec: MaskSpec | None = None,
        warmup_fps: float | None = None,
        analysis_fps: float | None = None,
        burst_fps: float | None = None,
    ) -> None:
        self.detector = detector
        self.config = config or detector.config
        self.warmup_fps = warmup_fps or self.config.warmup_fps
        self.analysis_fps = analysis_fps or self.config.analysis_fps
        self.burst_fps = burst_fps or self.config.burst_fps
        if (
            self.analysis_fps <= 0
            or not self.analysis_fps <= self.warmup_fps <= self.burst_fps
        ):
            raise ValueError("pipeline FPS values are invalid")
        self.gate = FastMotionGate(self.config, mask_spec or detector.mask_spec)
        self.stats = PipelineStats()
        self._last_analysis_time: float | None = None
        self._burst_until = float("-inf")

    def process(
        self, frame: np.ndarray, frame_index: int, time_seconds: float
    ) -> PipelineResult:
        self.stats.input_frames += 1
        gate_started = perf_counter()
        if self.config.gate_enabled:
            gate = self.gate.process(frame)
        else:
            gate = GateMetrics(
                warmed=True,
                suspect=False,
                strong=False,
                scene_change=False,
                score=0.0,
                threshold=1.0,
                changed_ratio=0.0,
                largest_component_ratio=0.0,
                difference_p95=0.0,
                global_motion_px=0.0,
                phase_response=0.0,
                reason="gate disabled",
            )
        self.stats.gate_compute_seconds += perf_counter() - gate_started
        if gate.suspect:
            self.stats.gate_suspect_frames += 1
            self._burst_until = max(
                self._burst_until,
                time_seconds + self.config.gate_hold_seconds,
            )
        if gate.strong:
            self.stats.gate_strong_frames += 1
        if gate.scene_change:
            self.stats.gate_scene_changes += 1
            self._burst_until = max(
                self._burst_until,
                time_seconds + self.config.gate_hold_seconds,
            )

        detector_active = self.detector.state in (
            DetectorState.PRE_ALERT,
            DetectorState.CONFIRMED_SHIFT,
        )
        if not self.detector.ready:
            mode = AnalysisMode.WARMUP
        elif detector_active or time_seconds <= self._burst_until:
            mode = AnalysisMode.BURST
        else:
            mode = AnalysisMode.NORMAL
        target_fps = {
            AnalysisMode.WARMUP: self.warmup_fps,
            AnalysisMode.NORMAL: self.analysis_fps,
            AnalysisMode.BURST: self.burst_fps,
        }[mode]
        interval = 1.0 / target_fps
        due = bool(
            self._last_analysis_time is None
            or time_seconds - self._last_analysis_time >= interval * 0.92
            or gate.scene_change
            or gate.strong
        )
        detection = None
        if due:
            analysis_started = perf_counter()
            detection = self.detector.process(
                frame,
                frame_index,
                time_seconds,
                external_suspicion=(mode == AnalysisMode.BURST),
                external_trigger=(gate.suspect or gate.strong),
            )
            self.stats.analysis_compute_seconds += perf_counter() - analysis_started
            self._last_analysis_time = time_seconds
            self.stats.analyzed_frames += 1
            if mode == AnalysisMode.WARMUP:
                self.stats.warmup_analysis_frames += 1
            elif mode == AnalysisMode.BURST:
                self.stats.burst_analysis_frames += 1
            else:
                self.stats.normal_analysis_frames += 1
            if detection is not None and detection.transition in (
                "pre_alert",
                "confirmed_shift",
            ):
                self._burst_until = max(
                    self._burst_until,
                    time_seconds + self.config.gate_hold_seconds,
                )

        return PipelineResult(
            frame_index=frame_index,
            time_seconds=time_seconds,
            mode=mode,
            gate=gate,
            analyzed=due,
            detection=detection,
        )

    def finish(self, frame_index: int, time_seconds: float) -> None:
        self.detector.finish(frame_index, time_seconds)


def _match_luminance(
    current: np.ndarray, reference: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    selected = mask > 0
    if not np.any(selected):
        return current
    current_median = float(np.median(current[selected]))
    reference_median = float(np.median(reference[selected]))
    adjusted = current.astype(np.float32) + reference_median - current_median
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def _align_translation(
    current: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    window = mask.astype(np.float32) / 255.0
    shift, response = cv2.phaseCorrelate(
        reference.astype(np.float32) * window,
        current.astype(np.float32) * window,
    )
    best: tuple[float, np.ndarray, float, float] | None = None
    for sign in (-1.0, 1.0):
        dx = sign * float(shift[0])
        dy = sign * float(shift[1])
        matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        aligned = cv2.warpAffine(
            current,
            matrix,
            (current.shape[1], current.shape[0]),
            borderMode=cv2.BORDER_REFLECT,
        )
        values = cv2.absdiff(aligned, reference)[mask > 0]
        error = float(np.median(values)) if values.size else float("inf")
        candidate = (error, aligned, dx, dy)
        if best is None or candidate[0] < best[0]:
            best = candidate
    assert best is not None
    return best[1], best[2], best[3], float(response)


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return float(value >= high)
    return float(np.clip((value - low) / (high - low), 0, 1))
