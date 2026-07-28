from __future__ import annotations

import cv2
import numpy as np
import pytest

from piece_shift_detector import DetectorConfig
from piece_shift_detector.detector import _sparse_rigid_pose
from piece_shift_detector.quality import measure_frame_quality
from piece_shift_detector.realtime import RealtimeShiftService
from piece_shift_detector.stabilization import BedStabilizer
from piece_shift_detector.stress import apply_stress, get_stress_profile


def _texture(height: int = 240, width: int = 320) -> np.ndarray:
    rng = np.random.default_rng(412)
    frame = rng.integers(25, 220, (height, width, 3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    for x in range(12, width, 29):
        cv2.line(frame, (x, 4), (x, height - 5), (240, 240, 240), 1)
    return frame


def test_registration_requires_consensus_across_bed_patches() -> None:
    reference = _texture()
    height, width = reference.shape[:2]
    patches = []
    for x0, y0, x1, y1 in (
        (5, 5, 95, 95),
        (width - 95, 5, width - 5, 95),
        (105, height - 85, 215, height - 5),
    ):
        patch = np.zeros((height, width), dtype=np.uint8)
        patch[y0:y1, x0:x1] = 255
        patches.append(patch)
    registration = np.maximum.reduce(patches)
    config = DetectorConfig(
        max_width=0,
        min_feature_matches=8,
        max_registration_patch_error=8.0,
        min_registration_patch_consensus=1.0,
    )
    stabilizer = BedStabilizer(reference, registration, config, patches)

    corrupted = reference.copy()
    corrupted[5:95, 5:95] = 0
    result = stabilizer.align(corrupted)

    assert not result.ok
    assert result.patch_count == 3
    assert result.patch_valid_count == 2
    assert result.patch_consensus < config.min_registration_patch_consensus
    assert "bed patch consensus" in result.reason


def test_quality_fails_closed_for_blur_and_extreme_exposure() -> None:
    frame = _texture()
    roi = np.full(frame.shape[:2], 255, dtype=np.uint8)
    config = DetectorConfig()

    blurred = cv2.GaussianBlur(frame, (51, 51), 0)
    blur_quality = measure_frame_quality(blurred, frame, roi, roi, config)
    assert not blur_quality.ok
    assert "blurred" in blur_quality.reason

    dark = np.zeros_like(frame)
    dark_quality = measure_frame_quality(dark, frame, roi, roi, config)
    assert not dark_quality.ok
    assert "underexposed" in dark_quality.reason


def test_sparse_pose_recovers_rigid_rotation_and_translation() -> None:
    first = cv2.cvtColor(_texture(), cv2.COLOR_BGR2GRAY)
    height, width = first.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 1.8, 1.0)
    matrix[:, 2] += (5.0, -3.0)
    second = cv2.warpAffine(
        first,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_REFLECT,
    )
    mask = np.zeros_like(first)
    cv2.rectangle(mask, (40, 35), (280, 205), 255, -1)

    pose = _sparse_rigid_pose(first, second, mask, DetectorConfig())

    assert pose.points >= 20
    assert pose.inlier_ratio >= 0.75
    assert abs(abs(pose.rotation_deg) - 1.8) <= 0.45
    assert abs(pose.scale - 1.0) <= 0.03
    assert pose.reprojection_error <= 1.5


def test_stress_profiles_are_deterministic_and_shape_preserving() -> None:
    frame = _texture(120, 180)
    profile = get_stress_profile("combined_conservative")
    first = apply_stress(frame, 42, profile)
    second = apply_stress(frame, 42, profile)

    assert first.shape == frame.shape
    assert np.array_equal(first, second)
    assert not np.array_equal(first, frame)


def test_realtime_service_drops_stale_frames_instead_of_backlogging() -> None:
    config = DetectorConfig(
        max_width=0,
        max_working_diagonal_px=0,
        warmup_frames=4,
        warmup_recent_frames=2,
        min_feature_matches=6,
        warmup_fps=30,
        analysis_fps=8,
        burst_fps=30,
    )
    service = RealtimeShiftService(config)
    service.start()
    frame = _texture(120, 180)
    try:
        for index in range(40):
            service.submit(frame, index, index / 30)
        assert service.stream_health(max_silence_seconds=1.0)["healthy"]
        with pytest.raises(ValueError, match="monotonic"):
            service.submit(frame, 41, 0.1)
    finally:
        service.stop()

    stats = service.snapshot_stats()
    assert stats["input_frames"] == 40
    assert stats["stale_frame_drops"] > 0
    assert stats["analyzed_frames"] < stats["input_frames"]
    assert stats["worker_errors"] == 0
