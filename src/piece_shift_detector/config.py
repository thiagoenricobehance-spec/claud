from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import hypot
from typing import Any


@dataclass(slots=True)
class DetectorConfig:
    """Production-oriented configuration.

    Pixel values are expressed for ``reference_diagonal_px`` and are scaled to
    the detector's working resolution. Ratios and scores are resolution
    independent. Temporal decisions use timestamps; frame counts remain as
    minimum evidence counts, not durations.
    """

    # Input / scale / baseline
    max_width: int = 720
    max_working_diagonal_px: float = 640.0
    reference_diagonal_px: float = 800.0
    warmup_frames: int = 24
    warmup_recent_frames: int = 3
    alert_arming_seconds: float = 0.75
    baseline_alpha: float = 0.006
    trusted_baseline_alpha: float = 0.65
    growth_baseline_alpha: float = 0.12
    roi_margin_ratio: float = 0.05
    registration_band_ratio: float = 0.14
    max_analysis_gap_seconds: float = 1.5
    stream_gap_warning_seconds: float = 0.75

    # ROI validity
    min_roi_area_ratio: float = 0.06
    max_roi_area_ratio: float = 0.96
    min_registration_area_ratio: float = 0.008
    min_registration_texture_std: float = 3.0

    # Registration
    orb_features: int = 1400
    orb_ratio_test: float = 0.76
    min_feature_matches: int = 22
    min_inlier_ratio: float = 0.42
    ransac_reproj_threshold: float = 3.0
    max_registration_error: float = 18.0
    max_registration_patch_error: float = 26.0
    min_registration_patch_consensus: float = 0.60
    max_corner_displacement_ratio: float = 0.22
    max_homography_condition: float = 35.0
    min_projected_area_ratio: float = 0.58
    max_projected_area_ratio: float = 1.60
    min_phase_response: float = 0.015
    registration_homography_complexity_penalty: float = 0.035
    registration_phase_complexity_penalty: float = 0.012

    # Image acquisition quality. A bad camera frame may be audited and used to
    # recover registration, but it cannot contribute to a confirmed alert.
    min_frame_quality: float = 0.30
    min_frame_laplacian_variance: float = 20.0
    min_frame_contrast_std: float = 5.0
    max_frame_dark_ratio: float = 0.94
    max_frame_bright_ratio: float = 0.94
    max_illumination_delta: float = 48.0
    max_chroma_delta: float = 58.0

    # Vision health. Confirmation is fail-closed when this is not healthy.
    min_registration_quality: float = 0.34
    health_degraded_failures: int = 2
    health_lost_failures: int = 5
    health_recovery_frames: int = 2
    confirm_healthy_streak: int = 2
    registration_failure_grace: int = 2
    scene_reset_failures: int = 6

    # Change segmentation
    min_diff_threshold: float = 16.0
    diff_mad_multiplier: float = 5.0
    min_changed_area_px: int = 220
    min_changed_area_ratio: float = 0.00045
    max_changed_area_ratio: float = 0.42
    morphology_kernel: int = 7
    max_component_aspect: float = 9.0
    min_component_extent: float = 0.10
    min_component_solidity: float = 0.16
    filament_edge_density_low: float = 0.28
    filament_edge_density_high: float = 0.45
    filament_laplacian_low: float = 30.0
    filament_laplacian_high: float = 60.0
    max_filamentarity: float = 0.52

    # Motion / object evidence
    min_pre_shift_px: float = 1.8
    min_confirm_shift_px: float = 4.0
    min_previous_motion_px: float = 0.75
    max_local_bed_motion_px: float = 3.0
    min_flow_coherence: float = 0.42
    min_pair_balance: float = 0.18
    anchor_band_ratio: float = 0.32
    min_pre_anchor_shift_px: float = 2.0
    min_confirm_anchor_shift_px: float = 3.8
    min_anchor_coherence: float = 0.26
    strong_pre_residual_px: float = 2.2
    strong_pre_raw_anchor_px: float = 15.0
    strong_pre_min_bbox_height_ratio: float = 0.0
    strong_confirm_residual_px: float = 12.0
    persistent_confirm_mass_px: float = 8.0
    persistent_confirm_anchor_px: float = 2.4
    persistent_confirm_score: float = 0.54
    mass_instability_pre_px: float = 8.0
    mass_instability_pre_score: float = 0.22
    contact_loss_min_motion_px: float = 6.0
    contact_loss_min_flow_coherence: float = 0.70
    contact_loss_min_pair_balance: float = 0.15
    contact_loss_min_seed_change_ratio: float = 0.035
    contact_loss_min_score: float = 0.55
    contact_loss_confirm_hits: int = 2
    contact_loss_confirm_seconds: float = 0.03
    sparse_max_corners: int = 220
    sparse_global_max_corners: int = 1200
    sparse_fb_error: float = 1.75
    dense_flow_scale: float = 0.50

    # Object-track continuity
    track_max_missed: int = 8
    track_min_iou: float = 0.04
    track_max_center_distance_ratio: float = 0.80
    track_continuity_bonus: float = 0.08
    min_track_age_pre: int = 2

    # Timestamp-based temporal decision
    pre_alert_score: float = 0.55
    confirmed_score: float = 0.70
    pre_window: int = 4
    pre_hits: int = 2
    pre_window_seconds: float = 0.45
    confirm_window: int = 7
    confirm_hits: int = 3
    confirm_window_seconds: float = 0.75
    clear_frames: int = 12
    clear_seconds: float = 1.0
    cooldown_frames: int = 15
    cooldown_seconds: float = 0.6
    latch_confirmed_until_reset: bool = True

    # Lightweight gate and adaptive heavy-analysis cadence
    gate_enabled: bool = True
    gate_max_width: int = 384
    input_fps_cap: float = 60.0
    warmup_fps: float = 24.0
    analysis_fps: float = 8.0
    burst_fps: float = 60.0
    gate_min_diff_threshold: float = 9.0
    gate_diff_mad_multiplier: float = 4.5
    gate_min_changed_ratio: float = 0.0007
    gate_max_changed_ratio: float = 0.42
    gate_score_threshold: float = 0.46
    gate_strong_score: float = 0.76
    gate_window: int = 3
    gate_hits: int = 2
    gate_noise_window: int = 240
    gate_adaptive_quantile: float = 0.995
    gate_adaptive_margin: float = 0.08
    gate_hold_seconds: float = 1.25
    gate_scene_change_ratio: float = 0.58

    # Auxiliary auto-pause eligibility. The detector never pauses hardware.
    pause_min_score: float = 0.78
    pause_min_displacement_px: float = 6.0
    pause_confirm_frames: int = 2
    pause_min_rigid_inlier_ratio: float = 0.42
    pause_min_rigid_points: int = 8
    pause_max_rigid_scale_error: float = 0.10

    # Offline normal-run calibration
    calibration_quantile: float = 0.995
    calibration_safety_multiplier: float = 1.8
    calibration_min_samples: int = 120

    # Audit
    flow_grid_step: int = 20
    save_all_frame_metrics: bool = True
    audit_flush_every: int = 30
    audit_pre_event_frames: int = 12

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> DetectorConfig:
        valid = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - valid)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(unknown)}")
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        """Reject unsafe or internally inconsistent policies early."""

        positive = {
            "reference_diagonal_px": self.reference_diagonal_px,
            "warmup_frames": self.warmup_frames,
            "warmup_recent_frames": self.warmup_recent_frames,
            "orb_features": self.orb_features,
            "min_feature_matches": self.min_feature_matches,
            "sparse_global_max_corners": self.sparse_global_max_corners,
            "max_registration_error": self.max_registration_error,
            "max_registration_patch_error": self.max_registration_patch_error,
            "min_frame_laplacian_variance": self.min_frame_laplacian_variance,
            "min_frame_contrast_std": self.min_frame_contrast_std,
            "max_illumination_delta": self.max_illumination_delta,
            "max_chroma_delta": self.max_chroma_delta,
            "stream_gap_warning_seconds": self.stream_gap_warning_seconds,
            "contact_loss_min_motion_px": self.contact_loss_min_motion_px,
            "morphology_kernel": self.morphology_kernel,
            "min_changed_area_px": self.min_changed_area_px,
            "pre_window": self.pre_window,
            "pre_hits": self.pre_hits,
            "confirm_window": self.confirm_window,
            "confirm_hits": self.confirm_hits,
            "contact_loss_confirm_hits": self.contact_loss_confirm_hits,
            "clear_frames": self.clear_frames,
            "cooldown_frames": self.cooldown_frames,
            "warmup_fps": self.warmup_fps,
            "analysis_fps": self.analysis_fps,
            "burst_fps": self.burst_fps,
            "gate_max_width": self.gate_max_width,
            "input_fps_cap": self.input_fps_cap,
            "calibration_min_samples": self.calibration_min_samples,
            "pause_min_rigid_points": self.pause_min_rigid_points,
            "pause_max_rigid_scale_error": self.pause_max_rigid_scale_error,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(
                "Configuration values must be positive: " + ", ".join(invalid)
            )

        probabilities = {
            "baseline_alpha": self.baseline_alpha,
            "growth_baseline_alpha": self.growth_baseline_alpha,
            "trusted_baseline_alpha": self.trusted_baseline_alpha,
            "min_inlier_ratio": self.min_inlier_ratio,
            "min_registration_quality": self.min_registration_quality,
            "min_registration_patch_consensus": (
                self.min_registration_patch_consensus
            ),
            "min_frame_quality": self.min_frame_quality,
            "max_frame_dark_ratio": self.max_frame_dark_ratio,
            "max_frame_bright_ratio": self.max_frame_bright_ratio,
            "min_changed_area_ratio": self.min_changed_area_ratio,
            "max_changed_area_ratio": self.max_changed_area_ratio,
            "min_flow_coherence": self.min_flow_coherence,
            "min_pair_balance": self.min_pair_balance,
            "min_anchor_coherence": self.min_anchor_coherence,
            "pre_alert_score": self.pre_alert_score,
            "confirmed_score": self.confirmed_score,
            "gate_score_threshold": self.gate_score_threshold,
            "gate_strong_score": self.gate_strong_score,
            "gate_adaptive_quantile": self.gate_adaptive_quantile,
            "calibration_quantile": self.calibration_quantile,
            "pause_min_score": self.pause_min_score,
            "pause_min_rigid_inlier_ratio": self.pause_min_rigid_inlier_ratio,
            "dense_flow_scale": self.dense_flow_scale,
            "mass_instability_pre_score": self.mass_instability_pre_score,
            "max_filamentarity": self.max_filamentarity,
            "contact_loss_min_flow_coherence": (self.contact_loss_min_flow_coherence),
            "contact_loss_min_pair_balance": self.contact_loss_min_pair_balance,
            "contact_loss_min_seed_change_ratio": (
                self.contact_loss_min_seed_change_ratio
            ),
            "contact_loss_min_score": self.contact_loss_min_score,
        }
        invalid = [
            name for name, value in probabilities.items() if not 0.0 < value <= 1.0
        ]
        if invalid:
            raise ValueError(
                "Configuration values must be in (0, 1]: " + ", ".join(invalid)
            )

        if self.warmup_recent_frames > self.warmup_frames:
            raise ValueError("warmup_recent_frames cannot exceed warmup_frames")
        if self.alert_arming_seconds < 0:
            raise ValueError("alert_arming_seconds cannot be negative")
        if self.max_width < 0:
            raise ValueError("max_width cannot be negative")
        if self.max_working_diagonal_px < 0:
            raise ValueError("max_working_diagonal_px cannot be negative")
        if self.contact_loss_confirm_seconds < 0:
            raise ValueError("contact_loss_confirm_seconds cannot be negative")
        if self.registration_homography_complexity_penalty < 0:
            raise ValueError(
                "registration_homography_complexity_penalty cannot be negative"
            )
        if self.registration_phase_complexity_penalty < 0:
            raise ValueError(
                "registration_phase_complexity_penalty cannot be negative"
            )
        if self.pre_hits > self.pre_window:
            raise ValueError("pre_hits cannot exceed pre_window")
        if self.confirm_hits > self.confirm_window:
            raise ValueError("confirm_hits cannot exceed confirm_window")
        if self.contact_loss_confirm_hits > self.confirm_window:
            raise ValueError("contact_loss_confirm_hits cannot exceed confirm_window")
        if self.confirmed_score <= self.pre_alert_score:
            raise ValueError("confirmed_score must be greater than pre_alert_score")
        if self.min_confirm_anchor_shift_px <= self.min_pre_anchor_shift_px:
            raise ValueError(
                "min_confirm_anchor_shift_px must exceed min_pre_anchor_shift_px"
            )
        if self.burst_fps < self.analysis_fps:
            raise ValueError("burst_fps must be greater than or equal to analysis_fps")
        if not self.analysis_fps <= self.warmup_fps <= self.burst_fps:
            raise ValueError("warmup_fps must be between analysis_fps and burst_fps")
        if self.min_roi_area_ratio >= self.max_roi_area_ratio:
            raise ValueError("min_roi_area_ratio must be below max_roi_area_ratio")
        if self.min_changed_area_ratio >= self.max_changed_area_ratio:
            raise ValueError(
                "min_changed_area_ratio must be below max_changed_area_ratio"
            )
        if self.gate_min_changed_ratio >= self.gate_max_changed_ratio:
            raise ValueError(
                "gate_min_changed_ratio must be below gate_max_changed_ratio"
            )

    def pixel_scale(self, shape: tuple[int, int]) -> float:
        height, width = shape
        return hypot(width, height) / self.reference_diagonal_px

    def px(
        self, value: float, shape: tuple[int, int], *, minimum: float = 0.0
    ) -> float:
        return max(minimum, value * self.pixel_scale(shape))

    def area_px(
        self, value: int | float, shape: tuple[int, int], *, minimum: int = 1
    ) -> int:
        scaled = round(float(value) * self.pixel_scale(shape) ** 2)
        return max(minimum, scaled)

    def kernel_px(self, value: int, shape: tuple[int, int], *, minimum: int = 3) -> int:
        scaled = max(minimum, round(value * self.pixel_scale(shape)))
        return scaled if scaled % 2 else scaled + 1
