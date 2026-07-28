from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "validate_video_regression.py"
SPEC = importlib.util.spec_from_file_location("video_regression", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_regression_case_evaluator_accepts_expected_times() -> None:
    summary = {
        "events": [
            {
                "status": "confirmed_shift",
                "pre_alert_time": 10.0,
                "confirmed_time": 10.05,
            }
        ]
    }
    case = {
        "expected_event_count": 1,
        "expected_confirmed_count": 1,
        "expected_pre_alert_time": 10.0,
        "expected_confirmed_time": 10.05,
        "time_tolerance_seconds": 0.001,
    }
    passed, _ = MODULE.evaluate_case(summary, case)
    assert passed


def test_regression_case_evaluator_rejects_false_alert() -> None:
    summary = {
        "events": [
            {
                "status": "pre_alert",
                "pre_alert_time": 4.0,
                "confirmed_time": None,
            }
        ]
    }
    case = {"expected_event_count": 0, "expected_confirmed_count": 0}
    passed, reasons = MODULE.evaluate_case(summary, case)
    assert not passed
    assert any("expected=0" in reason for reason in reasons)
