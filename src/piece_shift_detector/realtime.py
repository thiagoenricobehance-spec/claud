from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .config import DetectorConfig
from .detector import DetectionResult, PieceShiftDetector
from .masks import MaskSpec
from .pipeline import AnalysisMode, FastMotionGate, GateMetrics


@dataclass(slots=True, frozen=True)
class FramePacket:
    frame: np.ndarray
    frame_index: int
    time_seconds: float
    submitted_at: float
    gate: GateMetrics
    mode: AnalysisMode
    external_suspicion: bool


@dataclass(slots=True, frozen=True)
class RealtimeDetection:
    packet: FramePacket
    result: DetectionResult | None
    processing_seconds: float
    end_to_end_seconds: float


@dataclass(slots=True)
class RealtimeStats:
    input_frames: int = 0
    cadence_skips: int = 0
    stale_frame_drops: int = 0
    analyzed_frames: int = 0
    result_frames: int = 0
    worker_errors: int = 0
    input_gap_warnings: int = 0
    max_input_gap_seconds: float = 0.0
    gate_compute_seconds: float = 0.0
    analysis_compute_seconds: float = 0.0

    def to_dict(
        self,
        processing_samples: list[float],
        latency_samples: list[float],
    ) -> dict[str, int | float]:
        payload: dict[str, int | float] = asdict(self)
        payload.update(
            {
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
                "processing_p50_seconds": _percentile(
                    processing_samples, 50
                ),
                "processing_p95_seconds": _percentile(
                    processing_samples, 95
                ),
                "end_to_end_p50_seconds": _percentile(latency_samples, 50),
                "end_to_end_p95_seconds": _percentile(latency_samples, 95),
                "end_to_end_max_seconds": max(latency_samples, default=0.0),
            }
        )
        return payload


class LatestFrameBuffer:
    """Single-slot queue: fresh evidence replaces stale unprocessed evidence."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._packet: FramePacket | None = None
        self._closed = False

    def put(self, packet: FramePacket) -> bool:
        """Return true when an older unprocessed frame was replaced."""

        with self._condition:
            if self._closed:
                raise RuntimeError("frame buffer is closed")
            replaced = self._packet is not None
            self._packet = packet
            self._condition.notify()
            return replaced

    def get(self) -> FramePacket | None:
        with self._condition:
            while self._packet is None and not self._closed:
                self._condition.wait()
            packet = self._packet
            self._packet = None
            return packet

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class RealtimeShiftService:
    """Non-backlogging runtime for camera ingestion and heavy CV analysis.

    ``submit`` runs only the lightweight gate. The heavy detector owns a
    dedicated worker and consumes a single-slot latest-frame buffer. If the
    detector is slower than the camera, stale frames are counted and replaced
    instead of accumulating unbounded detection latency.
    """

    def __init__(
        self,
        config: DetectorConfig | None = None,
        mask_spec: MaskSpec | None = None,
        *,
        on_result: Callable[[RealtimeDetection], None] | None = None,
        result_history: int = 256,
    ) -> None:
        self.config = config or DetectorConfig()
        self.mask_spec = mask_spec or MaskSpec()
        self.detector = PieceShiftDetector(self.config, self.mask_spec)
        self.gate = FastMotionGate(self.config, self.mask_spec)
        self.on_result = on_result
        self.stats = RealtimeStats()
        self._buffer = LatestFrameBuffer()
        self._results: deque[RealtimeDetection] = deque(maxlen=result_history)
        self._processing_samples: deque[float] = deque(maxlen=4096)
        self._latency_samples: deque[float] = deque(maxlen=4096)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._next_analysis_time = float("-inf")
        self._burst_until = float("-inf")
        self._last_frame_index = 0
        self._last_time_seconds = 0.0
        self._error: BaseException | None = None
        self._last_input_time_seconds: float | None = None
        self._last_submit_wall: float | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def error(self) -> BaseException | None:
        return self._error

    def start(self) -> None:
        if self.running:
            return
        if self._thread is not None:
            raise RuntimeError("RealtimeShiftService cannot be restarted")
        self._thread = threading.Thread(
            target=self._worker,
            name="piece-shift-heavy-detector",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        frame: np.ndarray,
        frame_index: int,
        time_seconds: float,
    ) -> bool:
        """Submit a camera frame; return false when cadence intentionally skips it."""

        if not self.running:
            raise RuntimeError("RealtimeShiftService.start() must be called first")
        if self._error is not None:
            raise RuntimeError("heavy detector worker failed") from self._error

        if (
            self._last_input_time_seconds is not None
            and time_seconds < self._last_input_time_seconds
        ):
            raise ValueError("camera time_seconds must be monotonic")
        if self._last_input_time_seconds is not None:
            gap = time_seconds - self._last_input_time_seconds
            self.stats.max_input_gap_seconds = max(
                self.stats.max_input_gap_seconds,
                gap,
            )
            if gap > self.config.stream_gap_warning_seconds:
                self.stats.input_gap_warnings += 1
        self._last_input_time_seconds = time_seconds
        self._last_submit_wall = perf_counter()
        gate_started = perf_counter()
        gate = self.gate.process(frame)
        gate_elapsed = perf_counter() - gate_started
        self.stats.input_frames += 1
        self.stats.gate_compute_seconds += gate_elapsed

        if gate.suspect or gate.strong:
            self._burst_until = max(
                self._burst_until,
                time_seconds + self.config.gate_hold_seconds,
            )
        if not self.detector.ready:
            mode = AnalysisMode.WARMUP
            target_fps = self.config.warmup_fps
        elif time_seconds <= self._burst_until:
            mode = AnalysisMode.BURST
            target_fps = self.config.burst_fps
        else:
            mode = AnalysisMode.NORMAL
            target_fps = self.config.analysis_fps

        urgent = bool(gate.strong or gate.suspect)
        if not urgent and time_seconds < self._next_analysis_time:
            self.stats.cadence_skips += 1
            return False
        self._next_analysis_time = time_seconds + 1.0 / max(target_fps, 0.1)
        packet = FramePacket(
            frame=frame.copy(),
            frame_index=frame_index,
            time_seconds=time_seconds,
            submitted_at=perf_counter(),
            gate=gate,
            mode=mode,
            external_suspicion=bool(urgent or time_seconds <= self._burst_until),
        )
        if self._buffer.put(packet):
            self.stats.stale_frame_drops += 1
        return True

    def poll(self) -> list[RealtimeDetection]:
        with self._lock:
            results = list(self._results)
            self._results.clear()
        return results

    def snapshot_stats(self) -> dict[str, int | float]:
        with self._lock:
            processing = list(self._processing_samples)
            latency = list(self._latency_samples)
        return self.stats.to_dict(processing, latency)

    def stream_health(
        self,
        *,
        max_silence_seconds: float | None = None,
    ) -> dict[str, bool | float | str]:
        threshold = (
            max_silence_seconds
            if max_silence_seconds is not None
            else self.config.stream_gap_warning_seconds
        )
        silence = (
            perf_counter() - self._last_submit_wall
            if self._last_submit_wall is not None
            else float("inf")
        )
        healthy = bool(
            self.running
            and self._error is None
            and silence <= threshold
        )
        if self._error is not None:
            reason = f"worker failed: {self._error}"
        elif not self.running:
            reason = "service is not running"
        elif silence > threshold:
            reason = f"camera silent for {silence:.3f}s"
        else:
            reason = "stream healthy"
        return {
            "healthy": healthy,
            "silence_seconds": silence,
            "threshold_seconds": threshold,
            "reason": reason,
        }

    def stop(self, *, finalize: bool = True) -> None:
        self._buffer.close()
        if self._thread is not None:
            self._thread.join()
        if finalize:
            self.detector.finish(
                self._last_frame_index,
                self._last_time_seconds,
            )
        if self._error is not None:
            raise RuntimeError("heavy detector worker failed") from self._error

    def _worker(self) -> None:
        try:
            while True:
                packet = self._buffer.get()
                if packet is None:
                    return
                started = perf_counter()
                result = self.detector.process(
                    packet.frame,
                    packet.frame_index,
                    packet.time_seconds,
                    external_suspicion=packet.external_suspicion,
                    external_trigger=packet.gate.strong,
                )
                processing_seconds = perf_counter() - started
                latency_seconds = perf_counter() - packet.submitted_at
                detection = RealtimeDetection(
                    packet=packet,
                    result=result,
                    processing_seconds=processing_seconds,
                    end_to_end_seconds=latency_seconds,
                )
                self._last_frame_index = packet.frame_index
                self._last_time_seconds = packet.time_seconds
                self.stats.analyzed_frames += 1
                self.stats.analysis_compute_seconds += processing_seconds
                if result is not None:
                    self.stats.result_frames += 1
                with self._lock:
                    self._processing_samples.append(processing_seconds)
                    self._latency_samples.append(latency_seconds)
                    self._results.append(detection)
                if self.on_result is not None:
                    self.on_result(detection)
        except BaseException as error:
            self.stats.worker_errors += 1
            self._error = error
            self._buffer.close()


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))
