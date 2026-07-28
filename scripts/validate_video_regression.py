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
    parser.add_argument(
        "--stress-profiles",
        default="none",
        help=(
            "Comma-separated deterministic profiles, for example "
            "none,camera_jitter,light_flicker"
        ),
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

    profiles = [value.strip() for value in args.stress_profiles.split(",") if value]
    if not profiles:
        raise SystemExit("--stress-profiles cannot be empty")
    results: list[dict[str, Any]] = []
    for profile in profiles:
        for case in manifest["cases"]:
            case_output = output_root / profile / case["name"]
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
                "--stress-profile",
                profile,
            ]
            if config_path is not None:
                detector_args.extend(["--config", str(config_path)])
            exit_code = detector_main(detector_args)
            summary = json.loads(
                (case_output / "summary.json").read_text(encoding="utf-8")
            )
            evaluation_case = dict(case)
            if profile != "none":
                evaluation_case["time_tolerance_seconds"] = max(
                    float(case.get("time_tolerance_seconds", 0.0)),
                    float(case.get("stress_time_tolerance_seconds", 0.20)),
                )
            passed, reasons = evaluate_case(summary, evaluation_case)
            events = summary.get("events", [])
            confirmed_events = [
                event
                for event in events
                if event.get("status") == "confirmed_shift"
            ]
            results.append(
                {
                    "name": case["name"],
                    "stress_profile": profile,
                    "passed": passed and exit_code == 0,
                    "exit_code": exit_code,
                    "reasons": reasons,
                    "start": float(case["start"]),
                    "end": float(case["end"]),
                    "duration_seconds": float(case["end"]) - float(case["start"]),
                    "expected_event_count": int(case["expected_event_count"]),
                    "expected_confirmed_count": int(
                        case["expected_confirmed_count"]
                    ),
                    "actual_event_count": len(events),
                    "actual_confirmed_count": len(confirmed_events),
                    "physical_onset_time": case.get("physical_onset_time"),
                    "pre_alert_time": (
                        events[0].get("pre_alert_time") if events else None
                    ),
                    "confirmed_time": (
                        confirmed_events[0].get("confirmed_time")
                        if confirmed_events
                        else None
                    ),
                    "vision_degraded_frames": int(
                        summary.get("vision_degraded_frames", 0)
                    ),
                    "processed_frames": int(summary.get("processed_frames", 0)),
                    "monitoring_frames": int(
                        summary.get("monitoring_frames", 0)
                    ),
                    "monitoring_unavailable_frames": int(
                        summary.get("monitoring_unavailable_frames", 0)
                    ),
                    "analysis_compute_fps": float(
                        summary.get("pipeline", {}).get(
                            "analysis_compute_fps",
                            0.0,
                        )
                    ),
                    "configured_analysis_fps": float(
                        summary.get("analysis_fps", 0.0)
                    ),
                    "summary": str(case_output / "summary.json"),
                    "roi_file": str(roi_path),
                    "config_file": (
                        str(config_path) if config_path is not None else None
                    ),
                }
            )
            status = "PASS" if passed and exit_code == 0 else "FAIL"
            print(f"[{status}] {profile}/{case['name']}: {'; '.join(reasons)}")

    report = {
        "schema_version": 3,
        "video": str(video),
        "manifest": str(manifest_path),
        "stress_profiles": profiles,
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
    if "pre_alert_window" in case and events:
        actual = float(events[0]["pre_alert_time"])
        low, high = map(float, case["pre_alert_window"])
        if not low <= actual <= high:
            passed = False
            reasons.append(
                f"pre_alert={actual:.6f} outside [{low:.6f},{high:.6f}]"
            )
        else:
            reasons.append(f"pre_alert={actual:.6f}")
    elif "expected_pre_alert_time" in case and events:
        actual = float(events[0]["pre_alert_time"])
        expected = float(case["expected_pre_alert_time"])
        if abs(actual - expected) > tolerance:
            passed = False
            reasons.append(f"pre_alert={actual:.6f} expected={expected:.6f}")
        else:
            reasons.append(f"pre_alert={actual:.6f}")
    if "confirmed_window" in case and confirmed:
        actual = float(confirmed[0]["confirmed_time"])
        low, high = map(float, case["confirmed_window"])
        if not low <= actual <= high:
            passed = False
            reasons.append(
                f"confirmed_time={actual:.6f} outside [{low:.6f},{high:.6f}]"
            )
        else:
            reasons.append(f"confirmed_time={actual:.6f}")
    elif "expected_confirmed_time" in case and confirmed:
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
