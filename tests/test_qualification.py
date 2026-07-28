from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = (
    Path(__file__).parents[1] / "scripts" / "build_qualification_report.py"
)
SPEC = importlib.util.spec_from_file_location("qualification", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _case(
    *,
    expected: int,
    actual: int,
    duration: float = 10.0,
    profile: str = "none",
) -> dict[str, object]:
    return {
        "stress_profile": profile,
        "passed": expected == actual,
        "expected_event_count": expected,
        "expected_confirmed_count": expected,
        "actual_event_count": actual,
        "actual_confirmed_count": actual,
        "duration_seconds": duration,
        "physical_onset_time": 5.0 if expected else None,
        "pre_alert_time": 5.2 if expected and actual else None,
        "confirmed_time": 5.4 if expected and actual else None,
        "processed_frames": 100,
        "vision_degraded_frames": 0,
        "analysis_compute_fps": 16.0,
        "configured_analysis_fps": 8.0,
    }


def test_wilson_interval_does_not_overclaim_small_perfect_sample() -> None:
    low, high = MODULE.wilson_interval(6, 6)
    assert 0.60 < low < 0.62
    assert high == 1.0


def test_qualification_separates_independent_and_stress_evidence() -> None:
    report = {
        "cases": [
            _case(expected=1, actual=1),
            _case(expected=1, actual=1),
            _case(expected=0, actual=0, duration=3600.0),
            _case(
                expected=1,
                actual=1,
                profile="camera_jitter",
            ),
        ]
    }
    requirements = {
        "min_independent_positive_cases": 2,
        "min_independent_negative_hours": 1.0,
        "min_sensitivity": 1.0,
        "min_sensitivity_wilson95_lower": 0.30,
        "max_false_alert_rate_upper95_per_hour": 3.1,
        "max_pre_alert_latency_p95_seconds": 0.5,
        "max_confirm_latency_p95_seconds": 0.6,
        "min_vision_availability": 0.99,
        "min_analysis_capacity_ratio": 1.1,
        "required_stress_profiles": ["camera_jitter"],
        "min_stress_pass_rate": 1.0,
    }
    result = MODULE.build_qualification(
        [report],
        {"schema_version": 1, "auxiliary": requirements},
    )

    assert result["gates"]["auxiliary"]["qualified"]
    assert result["metrics"]["independent_positive_cases"] == 2
    assert result["metrics"]["stress_cases"] == 1


def test_qualification_fails_when_field_exposure_is_insufficient() -> None:
    report = {"cases": [_case(expected=1, actual=1)]}
    requirements = {
        "min_independent_positive_cases": 50,
        "min_independent_negative_hours": 200.0,
        "min_sensitivity": 0.99,
        "min_sensitivity_wilson95_lower": 0.95,
        "max_false_alert_rate_upper95_per_hour": 0.02,
        "min_vision_availability": 0.99,
        "min_analysis_capacity_ratio": 1.1,
        "required_stress_profiles": [],
        "min_stress_pass_rate": 0.0,
    }
    result = MODULE.build_qualification(
        [report],
        {"schema_version": 1, "auxiliary": requirements},
    )

    gate = result["gates"]["auxiliary"]
    assert not gate["qualified"]
    assert any("independent_positive_cases" in item for item in gate["blockers"])
    assert any("independent_negative_hours" in item for item in gate["blockers"])
