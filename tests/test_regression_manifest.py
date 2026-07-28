from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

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


def test_regression_windows_accept_earlier_detection_but_reject_pre_onset() -> None:
    case = {
        "expected_event_count": 1,
        "expected_confirmed_count": 1,
        "pre_alert_window": [9.8, 10.2],
        "confirmed_window": [10.0, 10.5],
    }
    good = {
        "events": [
            {
                "status": "confirmed_shift",
                "pre_alert_time": 9.9,
                "confirmed_time": 10.1,
            }
        ]
    }
    early = {
        "events": [
            {
                "status": "confirmed_shift",
                "pre_alert_time": 9.5,
                "confirmed_time": 10.1,
            }
        ]
    }

    assert MODULE.evaluate_case(good, case)[0]
    assert not MODULE.evaluate_case(early, case)[0]


def test_case_specific_roi_overrides_manifest_default(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    default_roi = tmp_path / "default.json"
    case_roi = tmp_path / "case.json"
    default_roi.write_text("{}", encoding="utf-8")
    case_roi.write_text("{}", encoding="utf-8")

    resolved = MODULE._manifest_resource(
        manifest_path,
        "case.json",
        required=True,
    )

    assert resolved == case_roi
    assert resolved != default_roi


def test_missing_regression_resource_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Regression resource"):
        MODULE._manifest_resource(
            tmp_path / "manifest.json",
            "missing.json",
            required=True,
        )
