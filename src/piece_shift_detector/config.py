from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass(slots=True)
class DetectorConfig:
    """Conservative defaults for a 720p-ish stream sampled at 8-12 FPS.

    Pixel thresholds are scaled by the working-frame diagonal, using 800 px as
    the reference diagonal. Area thresholds may be absolute or relative.
    """

    # Input / baseline
    max_width: int = 1280
    warmup_frames: int = 24
    warmup_recent_frames: int = 3
    baseline_alpha: float = 0.006
    growth_baseline_alpha: float = 0.16
    roi_margin_ratio: float = 0.05
    registration_band_ratio: float = 0.14

    # Registration
    orb_features: int = 1800
    orb_ratio_test: float = 0.76
    min_feature_matches: int = 22
    min_inlier_ratio: float = 0.42
    ransac_reproj_threshold: float = 3.0
    max_registration_error: float = 18.0
    max_corner_displacement_ratio: float = 0.22

    # Change segmentation
    min_diff_threshold: float = 16.0
    diff_mad_multiplier: float = 5.0
    min_changed_area_px: int = 220
    min_changed_area_ratio: float = 0.00045
    max_changed_area_ratio: float = 0.30
    morphology_kernel: int = 7
    max_component_aspect: float = 9.0
    min_component_extent: float = 0.10
    min_component_solidity: float = 0.16

    # Motion / object evidence
    min_pre_shift_px: float = 1.5
    min_confirm_shift_px: float = 3.5
    min_previous_motion_px: float = 0.65
    min_flow_coherence: float = 0.42
    min_pair_balance: float = 0.18
    anchor_band_ratio: float = 0.32
    min_pre_anchor_shift_px: float = 1.2
    min_confirm_anchor_shift_px: float = 2.8
    min_anchor_coherence: float = 0.38
    strong_pre_residual_px: float = 1.8
    strong_pre_raw_anchor_px: float = 20.0
    strong_pre_min_bbox_height_ratio: float = 0.0
    strong_confirm_residual_px: float = 12.0
    persistent_confirm_mass_px: float = 8.0
    sparse_max_corners: int = 220
    sparse_fb_error: float = 1.75

    # Temporal decision
    pre_alert_score: float = 0.46
    confirmed_score: float = 0.68
    pre_window: int = 4
    pre_hits: int = 2
    confirm_window: int = 7
    confirm_hits: int = 3
    clear_frames: int = 12
    cooldown_frames: int = 15
    registration_failure_grace: int = 4
    scene_reset_failures: int = 6

    # Audit
    flow_grid_step: int = 20
    save_all_frame_metrics: bool = True

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "DetectorConfig":
        valid = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - valid)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(unknown)}")
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
