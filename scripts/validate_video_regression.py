#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from piece_shift_detector.cli import main as detector_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run labeled real-video regression cases."
    )
    parser.add_argument("video", help="Local video path (not committed)")
    parser.add_argument(
        "--manifest",
        default="config/videoteste.regression.json",
        help="Regression manifest JSON",
    )
    parser.add_argument(
        "--output",
        help="Output root; defaults to a timestamped runs directory",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video = Path(args.video)
    manifest_path = Path(args.manifest)
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = Path(args.output or f"runs/regression-{timestamp}")
    output_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        case_output = output_root / case["name"]
        roi_path = _manifest_resource(
            manifest_path,
            case.get("roi_file", manifest.get("roi_file")),
            required=True,
        )
        config_path = _manifest_resource(
            manifest_path,
            case.get("config_file", manifest.get("config_file")),
            required=False,
        )
        detector_args = [
            str(video),
            "--output",
            str(case_output),
            "--start",
            str(case["start"]),
            "--end",
            str(case["end"]),
            "--roi-file",
            str(roi_path),
        ]
        if config_path is not None:
            detector_args.extend(["--config", str(config_path)])
        exit_code = detector_main(detector_args)
        summary = json.loads((case_output / "summary.json").read_text(encoding="utf-8"))
        passed, reasons = evaluate_case(summary, case)
        results.append(
            {
                "name": case["name"],
                "passed": passed and exit_code == 0,
                "exit_code": exit_code,
                "reasons": reasons,
                "summary": str(case_output / "summary.json"),
                "roi_file": str(roi_path),
                "config_file": str(config_path) if config_path is not None else None,
            }
        )
        status = "PASS" if passed and exit_code == 0 else "FAIL"
        print(f"[{status}] {case['name']}: {'; '.join(reasons)}")

    report = {
        "schema_version": 2,
        "video": str(video),
        "manifest": str(manifest_path),
        "passed": all(result["passed"] for result in results),
        "cases": results,
    }
    report_path = output_root / "regression_report.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(report_path)
    print(f"Regression report: {report_path}")
    return 0 if report["passed"] else 1


def _manifest_resource(
    manifest_path: Path,
    value: object,
    *,
    required: bool,
) -> Path | None:
    if value is None:
        if required:
            raise ValueError("Regression case needs an roi_file")
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = manifest_path.parent / path
    if not path.exists():
        raise FileNotFoundError(f"Regression resource not found: {path}")
    return path


def evaluate_case(
    summary: dict[str, Any], case: dict[str, Any]
) -> tuple[bool, list[str]]:
    events = summary.get("events", [])
    confirmed = [event for event in events if event.get("status") == "confirmed_shift"]
    reasons: list[str] = []
    passed = True

    expected_events = int(case["expected_event_count"])
    if len(events) != expected_events:
        passed = False
        reasons.append(f"events={len(events)} expected={expected_events}")
    else:
        reasons.append(f"events={len(events)}")

    expected_confirmed = int(case["expected_confirmed_count"])
    if len(confirmed) != expected_confirmed:
        passed = False
        reasons.append(f"confirmed={len(confirmed)} expected={expected_confirmed}")
    else:
        reasons.append(f"confirmed={len(confirmed)}")

    tolerance = float(case.get("time_tolerance_seconds", 0.0))
    if "expected_pre_alert_time" in case and events:
        actual = float(events[0]["pre_alert_time"])
        expected = float(case["expected_pre_alert_time"])
        if abs(actual - expected) > tolerance:
            passed = False
            reasons.append(f"pre_alert={actual:.6f} expected={expected:.6f}")
        else:
            reasons.append(f"pre_alert={actual:.6f}")
    if "expected_confirmed_time" in case and confirmed:
        actual = float(confirmed[0]["confirmed_time"])
        expected = float(case["expected_confirmed_time"])
        if abs(actual - expected) > tolerance:
            passed = False
            reasons.append(f"confirmed_time={actual:.6f} expected={expected:.6f}")
        else:
            reasons.append(f"confirmed_time={actual:.6f}")
    return passed, reasons


if __name__ == "__main__":
    raise SystemExit(main())
