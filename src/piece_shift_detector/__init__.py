"""Temporal physical-displacement detector for 3D-print monitoring."""

from .config import DetectorConfig
from .detector import (
    DetectionResult,
    EventRecord,
    PieceShiftDetector,
    SafetyDecision,
)
from .health import VisionHealth, VisionStatus
from .pipeline import AdaptiveShiftPipeline, GateMetrics

__all__ = [
    "AdaptiveShiftPipeline",
    "DetectionResult",
    "DetectorConfig",
    "EventRecord",
    "GateMetrics",
    "PieceShiftDetector",
    "SafetyDecision",
    "VisionHealth",
    "VisionStatus",
]

__version__ = "0.3.0"
