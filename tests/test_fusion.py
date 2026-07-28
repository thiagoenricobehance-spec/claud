from __future__ import annotations

from types import SimpleNamespace

from piece_shift_detector.detector import DetectorState
from piece_shift_detector.fusion import (
    FusionSeverity,
    SafetyFusion,
    YoloFault,
)
from piece_shift_detector.health import VisionStatus


def _detection(
    state: DetectorState,
    *,
    auto_pause: bool = False,
    vision: VisionStatus = VisionStatus.HEALTHY,
) -> SimpleNamespace:
    return SimpleNamespace(
        state=state,
        safety=SimpleNamespace(auto_pause_eligible=auto_pause),
        vision_health=SimpleNamespace(status=vision),
    )


def test_yolo_fault_alone_never_confirms_shift_or_pause() -> None:
    decision = SafetyFusion().combine(
        None,
        [YoloFault("spaghetti", 0.92, 10.0)],
        now_seconds=10.2,
    )

    assert decision.severity == FusionSeverity.WARNING
    assert not decision.shift_confirmed
    assert not decision.auto_pause_eligible
    assert "raise_print_fault_alert" in decision.actions


def test_yolo_can_increase_severity_but_not_temporal_state() -> None:
    decision = SafetyFusion().combine(
        _detection(DetectorState.PRE_ALERT),
        [YoloFault("warping", 0.81, 20.0)],
        now_seconds=20.1,
    )

    assert decision.temporal_state == "pre_alert"
    assert decision.severity == FusionSeverity.WARNING
    assert not decision.shift_confirmed
    assert not decision.auto_pause_eligible


def test_pause_eligibility_comes_only_from_confirmed_temporal_policy() -> None:
    blocked = SafetyFusion().combine(
        _detection(DetectorState.CONFIRMED_SHIFT, auto_pause=False),
        [YoloFault("nozzle_blob", 0.99, 30.0)],
        now_seconds=30.1,
    )
    eligible = SafetyFusion().combine(
        _detection(DetectorState.CONFIRMED_SHIFT, auto_pause=True),
        [],
        now_seconds=30.1,
    )

    assert blocked.shift_confirmed
    assert not blocked.auto_pause_eligible
    assert eligible.auto_pause_eligible
    assert "request_idempotent_pause" in eligible.actions


def test_stale_yolo_is_ignored_and_lost_vision_is_explicit() -> None:
    decision = SafetyFusion(max_yolo_age_seconds=1.0).combine(
        _detection(DetectorState.STABLE, vision=VisionStatus.LOST),
        [YoloFault("spaghetti", 0.95, 5.0)],
        now_seconds=8.0,
    )

    assert not decision.fresh_yolo_faults
    assert decision.severity == FusionSeverity.WARNING
    assert "raise_supervision_unavailable" in decision.actions
