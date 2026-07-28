from __future__ import annotations

import cv2
import numpy as np
import pytest

from piece_shift_detector import DetectorConfig, PieceShiftDetector
from piece_shift_detector.calibration import NormalRunCalibrator
from piece_shift_detector.masks import MaskSpec, MetricCalibration

HEIGHT = 180
WIDTH = 240


def _scene(shift_x: int = 0, light: int = 0) -> np.ndarray:
    rng = np.random.default_rng(42)
    frame = np.full((HEIGHT, WIDTH, 3), 70, dtype=np.uint8)
    noise = rng.normal(0, 7, (HEIGHT, WIDTH, 1)).astype(np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for x in range(12, WIDTH, 20):
        cv2.line(frame, (x, 8), (x, HEIGHT - 9), (95, 95, 95), 1)
    for y in range(12, HEIGHT, 18):
        cv2.line(frame, (8, y), (WIDTH - 9, y), (48, 48, 48), 1)
    x = 92 + shift_x
    cv2.rectangle(frame, (x, 70), (x + 48, 120), (185, 75, 30), -1)
    for px in range(x + 4, x + 45, 8):
        cv2.line(frame, (px, 74), (px, 116), (230, 125, 50), 2)
    if light:
        frame = np.clip(frame.astype(np.int16) + light, 0, 255).astype(np.uint8)
    return frame


def _config() -> DetectorConfig:
    return DetectorConfig(
        max_width=0,
        warmup_frames=5,
        warmup_recent_frames=2,
        min_feature_matches=6,
        registration_band_ratio=0.18,
        min_changed_area_px=35,
        min_changed_area_ratio=0.0002,
        min_diff_threshold=9.0,
        morphology_kernel=3,
        pre_alert_score=0.32,
        confirmed_score=0.55,
        min_pair_balance=0.06,
        min_flow_coherence=0.22,
        min_anchor_coherence=0.20,
        min_pre_anchor_shift_px=0.8,
        min_confirm_anchor_shift_px=2.0,
        min_pre_shift_px=0.7,
        min_confirm_shift_px=2.2,
        persistent_confirm_mass_px=3.0,
        pre_hits=2,
        confirm_hits=2,
        calibration_min_samples=8,
    )


def _mask() -> MaskSpec:
    return MaskSpec(
        bed_polygon=[(5, 5), (234, 5), (234, 174), (5, 174)],
        part_seed_polygons=[[(90, 68), (143, 68), (143, 123), (90, 123)]],
    )


def test_resolution_scaling_is_geometrically_consistent() -> None:
    config = DetectorConfig()
    assert config.pixel_scale((480, 640)) == pytest.approx(1.0)
    assert config.px(4.0, (960, 1280)) == pytest.approx(8.0)
    assert config.area_px(100, (960, 1280)) == 400
    assert config.kernel_px(6, (480, 640)) == 7


def test_invalid_safety_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="confirmed_score"):
        DetectorConfig.from_dict({"pre_alert_score": 0.7, "confirmed_score": 0.6})
    with pytest.raises(ValueError, match="burst_fps"):
        DetectorConfig.from_dict({"analysis_fps": 30, "burst_fps": 10})
    with pytest.raises(ValueError, match="Unknown"):
        DetectorConfig.from_dict({"mystery_threshold": 1})


def test_uniform_registration_region_fails_closed() -> None:
    detector = PieceShiftDetector(
        DetectorConfig(max_width=0),
        MaskSpec(bed_polygon=[(5, 5), (234, 5), (234, 174), (5, 174)]),
    )
    with pytest.raises(ValueError, match="insufficient texture"):
        detector.process(
            np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8),
            0,
            0.0,
        )


def test_registration_patches_are_merged_and_exclude_part_seed() -> None:
    spec = MaskSpec(
        profile_id="two-static-bed-patches",
        bed_polygon=[(5, 5), (234, 5), (234, 174), (5, 174)],
        registration_polygons=[
            [(10, 10), (80, 10), (80, 60), (10, 60)],
            [(155, 105), (225, 105), (225, 165), (155, 165)],
        ],
        part_seed_polygons=[[(35, 30), (65, 30), (65, 55), (35, 55)]],
    )
    roi, registration, _ = spec.build(
        (HEIGHT, WIDTH),
        margin_ratio=0.05,
        registration_band_ratio=0.14,
    )

    assert spec.profile_id == "two-static-bed-patches"
    assert roi[20, 20] == 255
    assert registration[20, 20] == 255
    assert registration[130, 180] == 255
    assert registration[40, 50] == 0


def test_metric_homography_converts_pixels_to_millimetres() -> None:
    calibration = MetricCalibration(
        image_points=[(0, 0), (100, 0), (100, 100), (0, 100)],
        world_points_mm=[(0, 0), (200, 0), (200, 200), (0, 200)],
    )
    points = np.asarray([[[25.0, 25.0]], [[35.0, 25.0]]], np.float32)
    world = cv2.perspectiveTransform(points, calibration.homography())
    assert np.linalg.norm(world[1, 0] - world[0, 0]) == pytest.approx(20.0, abs=1e-4)


def test_normal_run_calibration_is_valid_and_resolution_normalized() -> None:
    config = _config()
    detector = PieceShiftDetector(config, _mask())
    calibrator = NormalRunCalibrator(config)
    for index in range(28):
        result = detector.process(
            _scene(light=(index % 3) - 1),
            index,
            index / 10,
        )
        if result is not None:
            calibrator.observe(result)
    report = calibrator.finalize()
    assert report.valid
    assert report.sample_count >= config.calibration_min_samples
    assert (
        report.recommended_overrides["min_confirm_anchor_shift_px"]
        > report.recommended_overrides["min_pre_anchor_shift_px"]
    )
    DetectorConfig.from_dict(report.recommended_config)


def test_calibration_rejects_footage_containing_shift() -> None:
    config = _config()
    config.calibration_min_samples = 3
    detector = PieceShiftDetector(config, _mask())
    calibrator = NormalRunCalibrator(config)
    shifts = [0] * 10 + [2, 5, 9, 12] + [12] * 12
    for index, shift in enumerate(shifts):
        result = detector.process(
            _scene(shift_x=shift),
            index,
            index / 10,
            external_suspicion=shift > 0,
        )
        if result is not None:
            calibrator.observe(result)
    detector.finish(len(shifts) - 1, (len(shifts) - 1) / 10)
    report = calibrator.finalize()
    assert not report.valid
    assert report.contaminated_events >= 1
    assert any("shift transitions" in warning for warning in report.warnings)
