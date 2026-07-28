from __future__ import annotations

import cv2
import numpy as np

from piece_shift_detector import (
    AdaptiveShiftPipeline,
    DetectorConfig,
    PieceShiftDetector,
)
from piece_shift_detector.detector import CandidateMetrics
from piece_shift_detector.masks import MaskSpec
from piece_shift_detector.tracking import TemporalObjectTracker

HEIGHT = 240
WIDTH = 320


def _background() -> np.ndarray:
    rng = np.random.default_rng(77)
    frame = np.full((HEIGHT, WIDTH, 3), 68, dtype=np.uint8)
    noise = rng.normal(0, 7, (HEIGHT, WIDTH, 1)).astype(np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for x in range(16, WIDTH, 24):
        cv2.line(frame, (x, 8), (x, HEIGHT - 9), (92, 92, 92), 1)
    for y in range(14, HEIGHT, 22):
        cv2.line(frame, (8, y), (WIDTH - 9, y), (45, 45, 45), 1)
    return frame


def _frame(shift_x: int = 0) -> np.ndarray:
    frame = _background()
    x = 124 + shift_x
    cv2.rectangle(frame, (x, 90), (x + 68, 152), (178, 66, 24), -1)
    for px in range(x + 5, x + 64, 9):
        cv2.line(frame, (px, 94), (px, 148), (230, 120, 42), 2)
    cv2.circle(frame, (x + 20, 108), 5, (245, 160, 60), -1)
    return frame


def _config() -> DetectorConfig:
    return DetectorConfig(
        max_width=0,
        warmup_frames=6,
        warmup_recent_frames=2,
        min_feature_matches=7,
        registration_band_ratio=0.18,
        min_changed_area_px=45,
        min_changed_area_ratio=0.0002,
        min_diff_threshold=9,
        morphology_kernel=3,
        min_pre_shift_px=0.7,
        min_confirm_shift_px=2.2,
        min_pre_anchor_shift_px=0.8,
        min_confirm_anchor_shift_px=2.0,
        min_previous_motion_px=0.3,
        min_flow_coherence=0.22,
        min_anchor_coherence=0.20,
        min_pair_balance=0.06,
        pre_alert_score=0.32,
        confirmed_score=0.55,
        pre_hits=2,
        confirm_hits=2,
        persistent_confirm_mass_px=3.0,
        analysis_fps=8,
        burst_fps=30,
        gate_max_width=320,
        gate_score_threshold=0.40,
        gate_strong_score=0.70,
        gate_hits=1,
        gate_hold_seconds=0.65,
    )


def _mask() -> MaskSpec:
    return MaskSpec(
        bed_polygon=[(6, 6), (313, 6), (313, 233), (6, 233)],
        part_seed_polygons=[[(122, 88), (195, 88), (195, 155), (122, 155)]],
    )


def test_gate_bursts_on_onset_and_heavy_detector_confirms() -> None:
    config = _config()
    mask = _mask()
    detector = PieceShiftDetector(config, mask)
    pipeline = AdaptiveShiftPipeline(detector, config=config, mask_spec=mask)
    transitions: list[tuple[str, int]] = []
    gate_frames: list[int] = []
    onset = 66
    for index in range(110):
        shift = 0 if index < onset else min(12, (index - onset + 1) * 4)
        output = pipeline.process(_frame(shift), index, index / 30)
        if output.gate.suspect:
            gate_frames.append(index)
        if output.detection is not None and output.detection.transition:
            transitions.append((output.detection.transition, index))
    pipeline.finish(109, 109 / 30)

    assert gate_frames
    assert gate_frames[0] <= onset + 1
    pre = next(index for name, index in transitions if name == "pre_alert")
    confirmed = next(index for name, index in transitions if name == "confirmed_shift")
    assert onset <= pre < confirmed
    assert pipeline.stats.analyzed_frames < pipeline.stats.input_frames
    assert pipeline.stats.warmup_analysis_frames >= config.warmup_frames
    assert pipeline.stats.burst_analysis_frames > 0


def test_tracker_does_not_mix_two_unrelated_masses() -> None:
    tracker = TemporalObjectTracker(_config())
    first = CandidateMetrics(bbox=(20, 20, 30, 30), score=0.65)
    second = CandidateMetrics(bbox=(220, 150, 28, 28), score=0.60)
    selected = tracker.update([first, second], 1)
    assert selected is first
    first_id = first.track_id
    second_id = second.track_id
    assert first_id != second_id

    moved_second = CandidateMetrics(bbox=(224, 152, 28, 28), score=0.90)
    stable_first = CandidateMetrics(bbox=(21, 20, 30, 30), score=0.55)
    tracker.update([moved_second, stable_first], 2, preferred_track_id=first_id)
    assert stable_first.track_id == first_id
    assert moved_second.track_id == second_id


def test_tracker_keeps_calibrated_part_identity_when_contour_fragments() -> None:
    tracker = TemporalObjectTracker(_config())
    initial = CandidateMetrics(
        bbox=(80, 70, 100, 90),
        score=0.90,
        part_seed_index=0,
    )
    tracker.update([initial], 10)
    track_id = initial.track_id

    fragmented = CandidateMetrics(
        bbox=(145, 95, 28, 24),
        score=0.62,
        part_seed_index=0,
    )
    tracker.update([fragmented], 11, preferred_track_id=track_id)

    assert fragmented.track_id == track_id
