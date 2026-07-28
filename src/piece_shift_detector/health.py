from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .config import DetectorConfig
from .quality import FrameQuality
from .stabilization import RegistrationResult


class VisionStatus(str, Enum):
    WARMING_UP = "warming_up"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    LOST = "lost"


@dataclass(slots=True, frozen=True)
class VisionHealth:
    status: VisionStatus
    quality: float
    healthy_streak: int
    failure_streak: int
    confirmation_allowed: bool
    registration_quality: float
    frame_quality: float
    reason: str


class VisionHealthMonitor:
    """Convert per-frame registration into a fail-closed health state."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._status = VisionStatus.WARMING_UP
        self._healthy_streak = 0
        self._failure_streak = 0
        self._last_reason = "baseline is warming up"

    @property
    def status(self) -> VisionStatus:
        return self._status

    def warming(self) -> VisionHealth:
        self._status = VisionStatus.WARMING_UP
        self._healthy_streak = 0
        return self.snapshot(0.0, 0.0, "baseline is warming up")

    def reset(self) -> VisionHealth:
        self._failure_streak = 0
        self._last_reason = "scene reference reset"
        return self.warming()

    def update(
        self,
        registration: RegistrationResult,
        frame_quality: FrameQuality,
        *,
        baseline_ready: bool,
    ) -> tuple[VisionHealth, str | None]:
        previous = self._status
        frame_healthy = bool(
            registration.ok
            and registration.quality >= self.config.min_registration_quality
            and frame_quality.ok
            and frame_quality.score >= self.config.min_frame_quality
        )
        if frame_healthy:
            self._healthy_streak += 1
            self._failure_streak = 0
            if not baseline_ready:
                self._status = VisionStatus.WARMING_UP
                reason = "baseline is warming up"
            elif self._healthy_streak >= self.config.health_recovery_frames:
                self._status = VisionStatus.HEALTHY
                reason = "registration stable"
            else:
                self._status = VisionStatus.DEGRADED
                reason = "registration recovering"
        else:
            self._failure_streak += 1
            self._healthy_streak = 0
            if not baseline_ready:
                self._status = VisionStatus.WARMING_UP
            elif self._failure_streak >= self.config.health_lost_failures:
                self._status = VisionStatus.LOST
            elif self._failure_streak >= self.config.health_degraded_failures:
                self._status = VisionStatus.DEGRADED
            else:
                # One bad frame does not erase availability, but confirmation
                # still remains blocked because the healthy streak is zero.
                self._status = VisionStatus.DEGRADED
            reason = "; ".join(
                value
                for value in (registration.reason, frame_quality.reason)
                if value and "healthy" not in value
            ) or "visual evidence is not reliable"

        self._last_reason = reason
        transition = None
        if self._status != previous:
            if self._status == VisionStatus.HEALTHY:
                transition = "vision_recovered"
            elif self._status == VisionStatus.DEGRADED:
                transition = "vision_degraded"
            elif self._status == VisionStatus.LOST:
                transition = "vision_lost"
        combined_quality = min(registration.quality, frame_quality.score)
        return (
            self.snapshot(
                combined_quality,
                frame_quality.score,
                reason,
                registration_quality=registration.quality,
            ),
            transition,
        )

    def snapshot(
        self,
        quality: float,
        frame_quality: float = 0.0,
        reason: str | None = None,
        *,
        registration_quality: float | None = None,
    ) -> VisionHealth:
        confirmation_allowed = bool(
            self._status == VisionStatus.HEALTHY
            and self._healthy_streak >= self.config.confirm_healthy_streak
        )
        return VisionHealth(
            status=self._status,
            quality=float(quality),
            healthy_streak=self._healthy_streak,
            failure_streak=self._failure_streak,
            confirmation_allowed=confirmation_allowed,
            registration_quality=float(
                quality if registration_quality is None else registration_quality
            ),
            frame_quality=float(frame_quality),
            reason=reason or self._last_reason,
        )
