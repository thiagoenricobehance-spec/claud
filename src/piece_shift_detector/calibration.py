from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import DetectorConfig
from .detector import DetectionResult, DetectorState
from .pipeline import GateMetrics


@dataclass(slots=True)
class CalibrationReport:
    valid: bool
    sample_count: int
    rejected_samples: int
    contaminated_events: int
    normal_health_ratio: float
    quantile: float
    distributions: dict[str, dict[str, float]]
    recommended_overrides: dict[str, float]
    recommended_config: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "calibration_type": "normal-run-noise-envelope",
            "valid": self.valid,
            "sample_count": self.sample_count,
            "rejected_samples": self.rejected_samples,
            "contaminated_events": self.contaminated_events,
            "normal_health_ratio": self.normal_health_ratio,
            "quantile": self.quantile,
            "distributions": self.distributions,
            "recommended_overrides": self.recommended_overrides,
            "recommended_config": self.recommended_config,
            "warnings": self.warnings,
        }


class NormalRunCalibrator:
    """Estimate conservative floors from footage known to be fault-free.

    Samples are normalized back to the configured reference diagonal, so a
    profile can be reused across detector working resolutions. The calibrator
    refuses to declare a profile valid when the run contains a shift event.
    """

    _METRIC_NAMES = (
        "score",
        "displacement_px_ref",
        "raw_anchor_motion_px_ref",
        "mass_displacement_px_ref",
        "previous_motion_px_ref",
        "area_ratio",
        "registration_error",
        "registration_quality",
        "gate_score",
        "gate_changed_ratio",
    )

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._values: dict[str, list[float]] = {name: [] for name in self._METRIC_NAMES}
        self._rejected = 0
        self._event_count = 0
        self._health_total = 0
        self._health_good = 0

    def observe(self, result: DetectionResult, gate: GateMetrics | None = None) -> None:
        self._health_total += 1
        if result.vision_health.status.value == "healthy":
            self._health_good += 1
        if result.transition in ("pre_alert", "confirmed_shift"):
            self._event_count += 1
        if (
            result.state != DetectorState.STABLE
            or not result.vision_health.confirmation_allowed
            or result.transition is not None
        ):
            self._rejected += 1
            return

        scale = self.config.pixel_scale(result.current.shape[:2])
        scale = max(scale, 1e-6)
        metrics = result.metrics
        sample = {
            "score": metrics.score,
            "displacement_px_ref": metrics.displacement_px / scale,
            "raw_anchor_motion_px_ref": (metrics.raw_anchor_motion_px / scale),
            "mass_displacement_px_ref": (metrics.mass_displacement_px / scale),
            "previous_motion_px_ref": metrics.previous_motion_px / scale,
            "area_ratio": metrics.area_ratio,
            "registration_error": result.registration.error,
            "registration_quality": result.registration.quality,
            "gate_score": gate.score if gate is not None else 0.0,
            "gate_changed_ratio": (gate.changed_ratio if gate is not None else 0.0),
        }
        for name, value in sample.items():
            if np.isfinite(value):
                self._values[name].append(float(value))

    def finalize(self) -> CalibrationReport:
        samples = len(self._values["score"])
        distributions = {
            name: _distribution(values, self.config.calibration_quantile)
            for name, values in self._values.items()
        }

        def q(name: str) -> float:
            return distributions[name]["q"]

        multiplier = self.config.calibration_safety_multiplier

        pre_anchor = max(
            self.config.min_pre_anchor_shift_px,
            q("displacement_px_ref") * multiplier + 0.25,
        )
        confirm_anchor = max(
            self.config.min_confirm_anchor_shift_px,
            pre_anchor * 1.75,
            q("displacement_px_ref") * (multiplier + 0.9) + 0.5,
        )
        previous_motion = max(
            self.config.min_previous_motion_px,
            q("previous_motion_px_ref") * 1.45 + 0.10,
        )
        pre_score = max(
            self.config.pre_alert_score,
            min(0.72, q("score") + 0.08),
        )
        confirmed_score = max(
            self.config.confirmed_score,
            min(0.92, max(pre_score + 0.16, q("score") + 0.20)),
        )
        gate_score = max(
            self.config.gate_score_threshold,
            min(
                self.config.gate_strong_score - 0.04,
                q("gate_score") + self.config.gate_adaptive_margin,
            ),
        )
        overrides = {
            "min_pre_anchor_shift_px": round(pre_anchor, 4),
            "min_confirm_anchor_shift_px": round(confirm_anchor, 4),
            "min_previous_motion_px": round(previous_motion, 4),
            "pre_alert_score": round(pre_score, 4),
            "confirmed_score": round(confirmed_score, 4),
            "gate_score_threshold": round(gate_score, 4),
        }
        recommended = self.config.to_dict()
        recommended.update(overrides)
        warnings: list[str] = []
        if self._event_count:
            warnings.append(
                "Calibration footage produced shift transitions; use known-normal "
                "footage before applying this profile."
            )
        if samples < self.config.calibration_min_samples:
            warnings.append(
                f"Only {samples} healthy samples were available; at least "
                f"{self.config.calibration_min_samples} are required."
            )
        health_ratio = self._health_good / max(1, self._health_total)
        if health_ratio < 0.90:
            warnings.append(
                f"Vision was healthy for only {health_ratio:.1%} of analyzed frames."
            )
        valid = bool(
            self._event_count == 0
            and samples >= self.config.calibration_min_samples
            and health_ratio >= 0.90
        )
        return CalibrationReport(
            valid=valid,
            sample_count=samples,
            rejected_samples=self._rejected,
            contaminated_events=self._event_count,
            normal_health_ratio=health_ratio,
            quantile=self.config.calibration_quantile,
            distributions=distributions,
            recommended_overrides=overrides,
            recommended_config=recommended,
            warnings=warnings,
        )


def _distribution(values: list[float], quantile: float) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "mad": 0.0, "q": 0.0, "max": 0.0}
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    return {
        "median": median,
        "mad": float(np.median(np.abs(array - median))),
        "q": float(np.quantile(array, quantile)),
        "max": float(np.max(array)),
    }
