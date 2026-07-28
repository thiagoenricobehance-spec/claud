from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .detector import DetectionResult, DetectorState
from .health import VisionStatus


class FusionSeverity(str, Enum):
    INFO = "info"
    WATCH = "watch"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(slots=True, frozen=True)
class YoloFault:
    """Fault-model evidence; it is never physical-shift confirmation."""

    label: str
    confidence: float
    time_seconds: float


@dataclass(slots=True, frozen=True)
class FusionDecision:
    severity: FusionSeverity
    temporal_state: str
    fresh_yolo_faults: tuple[YoloFault, ...]
    shift_confirmed: bool
    auto_pause_eligible: bool
    actions: tuple[str, ...]
    reason: str


class SafetyFusion:
    """Combine independent fault and physical-displacement channels safely."""

    def __init__(
        self,
        *,
        min_yolo_confidence: float = 0.60,
        max_yolo_age_seconds: float = 2.0,
    ) -> None:
        if not 0.0 < min_yolo_confidence <= 1.0:
            raise ValueError("min_yolo_confidence must be in (0, 1]")
        if max_yolo_age_seconds <= 0:
            raise ValueError("max_yolo_age_seconds must be positive")
        self.min_yolo_confidence = min_yolo_confidence
        self.max_yolo_age_seconds = max_yolo_age_seconds

    def combine(
        self,
        detection: DetectionResult | None,
        yolo_faults: list[YoloFault],
        *,
        now_seconds: float,
    ) -> FusionDecision:
        fresh = tuple(
            fault
            for fault in yolo_faults
            if fault.confidence >= self.min_yolo_confidence
            and 0.0 <= now_seconds - fault.time_seconds <= self.max_yolo_age_seconds
        )
        temporal_state = (
            detection.state.value if detection is not None else "unavailable"
        )
        shift_confirmed = bool(
            detection is not None
            and detection.state == DetectorState.CONFIRMED_SHIFT
        )
        pre_alert = bool(
            detection is not None
            and detection.state == DetectorState.PRE_ALERT
        )
        vision_unavailable = bool(
            detection is not None
            and detection.vision_health.status
            in (VisionStatus.DEGRADED, VisionStatus.LOST)
        )
        # This assignment is intentionally one-way. YOLO evidence never
        # participates in the boolean expression.
        auto_pause_eligible = bool(
            detection is not None
            and shift_confirmed
            and detection.safety.auto_pause_eligible
        )

        actions: list[str] = []
        reasons: list[str] = []
        if shift_confirmed:
            severity = FusionSeverity.CRITICAL
            actions.extend(("preserve_evidence", "raise_shift_alert"))
            reasons.append("physical shift independently confirmed")
        elif pre_alert:
            severity = FusionSeverity.WATCH
            actions.extend(("preserve_evidence", "increase_inspection"))
            reasons.append("possible physical instability")
        else:
            severity = FusionSeverity.INFO

        if fresh:
            actions.append("raise_print_fault_alert")
            labels = ", ".join(sorted({fault.label for fault in fresh}))
            reasons.append(f"YOLO fault evidence: {labels}")
            if shift_confirmed:
                severity = FusionSeverity.CRITICAL
            elif pre_alert:
                severity = FusionSeverity.WARNING
            else:
                severity = FusionSeverity.WARNING

        if vision_unavailable:
            actions.append("raise_supervision_unavailable")
            reasons.append(
                f"temporal vision is {detection.vision_health.status.value}"
            )
            if severity in (FusionSeverity.INFO, FusionSeverity.WATCH):
                severity = FusionSeverity.WARNING

        if auto_pause_eligible:
            actions.append("request_idempotent_pause")
            reasons.append("temporal pause policy independently satisfied")

        return FusionDecision(
            severity=severity,
            temporal_state=temporal_state,
            fresh_yolo_faults=fresh,
            shift_confirmed=shift_confirmed,
            auto_pause_eligible=auto_pause_eligible,
            actions=tuple(dict.fromkeys(actions)),
            reason="; ".join(reasons) if reasons else "no active safety evidence",
        )
