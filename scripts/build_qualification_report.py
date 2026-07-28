#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build evidence-based industrial qualification gates."
    )
    parser.add_argument(
        "reports",
        nargs="+",
        help="Regression report JSON files; profile=none is independent evidence",
    )
    parser.add_argument(
        "--policy",
        default="config/industrial-qualification.example.json",
        help="Qualification policy JSON",
    )
    parser.add_argument(
        "--output",
        default="runs/qualification-report.json",
        help="Output report JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    policy = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    reports = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in args.reports
    ]
    report = build_qualification(reports, policy)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(output)
    for name, result in report["gates"].items():
        print(
            f"[{'QUALIFIED' if result['qualified'] else 'NOT QUALIFIED'}] "
            f"{name}: {len(result['blockers'])} blocker(s)"
        )
        for blocker in result["blockers"]:
            print(f"  - {blocker}")
    print(f"Qualification report: {output}")
    return 0 if all(
        result["qualified"] for result in report["gates"].values()
    ) else 1


def build_qualification(
    reports: list[dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    cases = [
        case
        for report in reports
        for case in report.get("cases", [])
    ]
    independent = [
        case for case in cases if case.get("stress_profile", "none") == "none"
    ]
    stress = [
        case for case in cases if case.get("stress_profile", "none") != "none"
    ]
    positives = [
        case
        for case in independent
        if int(case.get("expected_confirmed_count", 0)) > 0
    ]
    negatives = [
        case
        for case in independent
        if int(case.get("expected_event_count", 0)) == 0
    ]
    true_positives = sum(
        int(case.get("actual_confirmed_count", 0)) > 0 for case in positives
    )
    false_alerts = sum(
        int(case.get("actual_event_count", 0)) for case in negatives
    )
    negative_hours = sum(
        float(case.get("duration_seconds", 0.0)) for case in negatives
    ) / 3600.0
    sensitivity = true_positives / len(positives) if positives else 0.0
    sensitivity_low, sensitivity_high = wilson_interval(
        true_positives,
        len(positives),
    )
    false_rate = (
        false_alerts / negative_hours if negative_hours > 0 else float("inf")
    )
    false_rate_upper = poisson_rate_upper95(false_alerts, negative_hours)
    pre_latencies = _latencies(positives, "pre_alert_time")
    confirm_latencies = _latencies(positives, "confirmed_time")
    monitoring_frames = sum(
        int(case.get("monitoring_frames", case.get("processed_frames", 0)))
        for case in independent
    )
    monitoring_unavailable = sum(
        int(
            case.get(
                "monitoring_unavailable_frames",
                case.get("vision_degraded_frames", 0),
            )
        )
        for case in independent
    )
    vision_availability = (
        1.0 - monitoring_unavailable / monitoring_frames
        if monitoring_frames > 0
        else 0.0
    )
    capacity_ratios = [
        float(case.get("analysis_compute_fps", 0.0))
        / float(case.get("configured_analysis_fps", 1.0))
        for case in independent
        if float(case.get("configured_analysis_fps", 0.0)) > 0
    ]
    stress_profiles = sorted(
        {
            str(case.get("stress_profile"))
            for case in stress
            if case.get("stress_profile")
        }
    )
    stress_pass_rate = (
        sum(bool(case.get("passed")) for case in stress) / len(stress)
        if stress
        else 0.0
    )
    metrics = {
        "independent_positive_cases": len(positives),
        "true_positive_cases": true_positives,
        "sensitivity": sensitivity,
        "sensitivity_wilson95": [sensitivity_low, sensitivity_high],
        "independent_negative_cases": len(negatives),
        "independent_negative_hours": negative_hours,
        "false_alerts": false_alerts,
        "false_alert_rate_per_hour": false_rate,
        "false_alert_rate_upper95_per_hour": false_rate_upper,
        "pre_alert_latency_p95_seconds": _percentile(pre_latencies, 95),
        "confirm_latency_p95_seconds": _percentile(confirm_latencies, 95),
        "vision_availability": vision_availability,
        "analysis_capacity_ratio_min": min(capacity_ratios, default=0.0),
        "stress_profiles": stress_profiles,
        "stress_cases": len(stress),
        "stress_pass_rate": stress_pass_rate,
        "note": (
            "Stress variants are metamorphic robustness checks and are not "
            "counted as independent field observations."
        ),
    }
    gates = {
        name: evaluate_policy(metrics, requirements)
        for name, requirements in policy.items()
        if name != "schema_version"
    }
    return {
        "schema_version": 1,
        "status": (
            "qualified"
            if all(result["qualified"] for result in gates.values())
            else "not_qualified"
        ),
        "metrics": metrics,
        "gates": gates,
    }


def evaluate_policy(
    metrics: dict[str, Any],
    policy: dict[str, Any],
) -> dict[str, Any]:
    blockers: list[str] = []
    checks = (
        (
            "independent_positive_cases",
            ">=",
            "min_independent_positive_cases",
        ),
        ("independent_negative_hours", ">=", "min_independent_negative_hours"),
        ("sensitivity", ">=", "min_sensitivity"),
        (
            "false_alert_rate_upper95_per_hour",
            "<=",
            "max_false_alert_rate_upper95_per_hour",
        ),
        ("vision_availability", ">=", "min_vision_availability"),
        ("analysis_capacity_ratio_min", ">=", "min_analysis_capacity_ratio"),
        ("stress_pass_rate", ">=", "min_stress_pass_rate"),
    )
    for metric_name, operation, policy_name in checks:
        if policy_name not in policy:
            continue
        actual = float(metrics[metric_name])
        expected = float(policy[policy_name])
        passed = actual >= expected if operation == ">=" else actual <= expected
        if not passed:
            blockers.append(
                f"{metric_name}={actual:.6g} needs {operation}{expected:.6g}"
            )
    sensitivity_lower = float(metrics["sensitivity_wilson95"][0])
    required_lower = float(policy["min_sensitivity_wilson95_lower"])
    if sensitivity_lower < required_lower:
        blockers.append(
            "sensitivity_wilson95_lower="
            f"{sensitivity_lower:.6g} needs >={required_lower:.6g}"
        )
    for metric_name, policy_name in (
        (
            "pre_alert_latency_p95_seconds",
            "max_pre_alert_latency_p95_seconds",
        ),
        (
            "confirm_latency_p95_seconds",
            "max_confirm_latency_p95_seconds",
        ),
    ):
        if policy_name in policy:
            actual = float(metrics[metric_name])
            expected = float(policy[policy_name])
            if actual > expected:
                blockers.append(
                    f"{metric_name}={actual:.6g} needs <={expected:.6g}"
                )
    required_profiles = set(policy.get("required_stress_profiles", []))
    missing_profiles = sorted(required_profiles - set(metrics["stress_profiles"]))
    if missing_profiles:
        blockers.append("missing stress profiles: " + ", ".join(missing_profiles))
    return {
        "qualified": not blockers,
        "blockers": blockers,
        "policy": policy,
    }


def wilson_interval(
    successes: int,
    trials: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    if trials <= 0:
        return 0.0, 1.0
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    spread = (
        z
        * sqrt(
            proportion * (1.0 - proportion) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return max(0.0, center - spread), min(1.0, center + spread)


def poisson_rate_upper95(events: int, exposure_hours: float) -> float:
    if exposure_hours <= 0:
        return float("inf")
    if events == 0:
        return -np.log(0.05) / exposure_hours
    # Conservative normal approximation; production qualification should use
    # an exact chi-square bound when scipy is available.
    return (events + 1.645 * sqrt(events + 1.0) + 1.0) / exposure_hours


def _latencies(
    cases: list[dict[str, Any]],
    time_field: str,
) -> list[float]:
    return [
        max(
            0.0,
            float(case[time_field]) - float(case["physical_onset_time"]),
        )
        for case in cases
        if case.get(time_field) is not None
        and case.get("physical_onset_time") is not None
    ]


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return float("inf")
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


if __name__ == "__main__":
    raise SystemExit(main())
