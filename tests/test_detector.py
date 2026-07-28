from __future__ import annotations

import cv2
import numpy as np

from piece_shift_detector import DetectorConfig, PieceShiftDetector
from piece_shift_detector.masks import MaskSpec

HEIGHT = 240
WIDTH = 320


def _background() -> np.ndarray:
    rng = np.random.default_rng(7)
    frame = np.full((HEIGHT, WIDTH, 3), (72, 72, 72), dtype=np.uint8)
    noise = rng.normal(0, 8, (HEIGHT, WIDTH, 1)).astype(np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for x in range(20, WIDTH, 28):
        cv2.line(frame, (x, 15), (x, HEIGHT - 15), (88, 88, 88), 1)
    for y in range(20, HEIGHT, 26):
        cv2.line(frame, (15, y), (WIDTH - 15, y), (55, 55, 55), 1)
    cv2.rectangle(frame, (10, 10), (WIDTH - 11, HEIGHT - 11), (120, 120, 120), 3)
    return frame


def _frame(
    shift_x: int = 0,
    *,
    camera_x: int = 0,
    light: int = 0,
    nozzle_x: int | None = None,
) -> np.ndarray:
    frame = _background()
    x, y, width, height = 125 + shift_x, 92, 66, 56
    cv2.rectangle(frame, (x, y), (x + width, y + height), (175, 70, 25), -1)
    for px in range(x + 5, x + width, 9):
        cv2.line(frame, (px, y + 4), (px, y + height - 4), (220, 110, 35), 2)
    cv2.circle(frame, (x + 18, y + 17), 5, (235, 150, 60), -1)
    if nozzle_x is not None:
        cv2.rectangle(frame, (nozzle_x, 42), (nozzle_x + 12, 90), (190, 190, 190), -1)
        cv2.line(frame, (nozzle_x + 6, 90), (nozzle_x + 6, 118), (210, 210, 210), 3)
    if light:
        frame = np.clip(frame.astype(np.int16) + light, 0, 255).astype(np.uint8)
    if camera_x:
        matrix = np.float32([[1, 0, camera_x], [0, 1, 0]])
        frame = cv2.warpAffine(
            frame, matrix, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT
        )
    return frame


def _growing_frame(
    growth: int,
    *,
    camera_x: int = 0,
    light: int = 0,
) -> np.ndarray:
    frame = _background()
    left, base_y, width = 125, 150, 66
    height = 34 + growth
    top = base_y - height
    cv2.rectangle(
        frame,
        (left, top),
        (left + width, base_y),
        (175, 70, 25),
        -1,
    )
    for px in range(left + 5, left + width, 9):
        cv2.line(
            frame,
            (px, top + 4),
            (px, base_y - 4),
            (220, 110, 35),
            2,
        )
    if light:
        frame = np.clip(frame.astype(np.int16) + light, 0, 255).astype(np.uint8)
    if camera_x:
        matrix = np.float32([[1, 0, camera_x], [0, 1, 0]])
        frame = cv2.warpAffine(
            frame,
            matrix,
            (WIDTH, HEIGHT),
            borderMode=cv2.BORDER_REFLECT,
        )
    return frame


def _config() -> DetectorConfig:
    return DetectorConfig(
        max_width=0,
        warmup_frames=8,
        baseline_alpha=0.002,
        registration_band_ratio=0.18,
        min_feature_matches=8,
        min_changed_area_px=70,
        min_changed_area_ratio=0.0002,
        min_diff_threshold=10,
        min_pre_shift_px=0.8,
        min_confirm_shift_px=2.5,
        min_previous_motion_px=0.35,
        min_flow_coherence=0.28,
        min_pair_balance=0.08,
        morphology_kernel=3,
        pre_alert_score=0.34,
        confirmed_score=0.55,
        pre_window=4,
        pre_hits=2,
        confirm_window=6,
        confirm_hits=2,
        clear_frames=8,
    )


def _detector() -> PieceShiftDetector:
    return PieceShiftDetector(
        _config(),
        MaskSpec(
            bed_polygon=[(8, 8), (311, 8), (311, 231), (8, 231)],
            ignore_rects=[(0, 0, WIDTH, 6)],
        ),
    )


def test_global_jitter_and_light_do_not_confirm() -> None:
    detector = _detector()
    transitions = []
    frames = []
    for index in range(34):
        jitter = (index % 3) - 1
        light = (index % 5) - 2
        nozzle = 40 + index * 7 if 14 <= index <= 18 else None
        frames.append(_frame(camera_x=jitter, light=light, nozzle_x=nozzle))
    for index, frame in enumerate(frames):
        result = detector.process(frame, index, index / 10)
        if result and result.transition:
            transitions.append(result.transition)
    detector.finish(len(frames) - 1, (len(frames) - 1) / 10)
    assert "confirmed_shift" not in transitions


def test_real_mass_shift_prealerts_before_confirmation() -> None:
    detector = _detector()
    transitions: list[tuple[str, int]] = []
    shifts = [0] * 14 + [1, 3, 6, 9] + [9] * 16
    for index, shift in enumerate(shifts):
        frame = _frame(
            shift_x=shift,
            camera_x=(index % 3) - 1,
            light=(index % 4) - 2,
        )
        result = detector.process(frame, index, index / 10)
        if result and result.transition:
            transitions.append((result.transition, index))
    detector.finish(len(shifts) - 1, (len(shifts) - 1) / 10)

    pre = next(frame for name, frame in transitions if name == "pre_alert")
    confirmed = next(frame for name, frame in transitions if name == "confirmed_shift")
    assert pre < confirmed
    assert confirmed <= 23
    assert detector.events[0].max_displacement_px >= 2.9
    assert detector.events[0].status == "confirmed_shift"


def test_vertical_growth_with_fixed_bed_contact_does_not_alert() -> None:
    detector = _detector()
    transitions: list[str] = []
    for index in range(42):
        growth = max(0, index - 10)
        result = detector.process(
            _growing_frame(
                growth,
                camera_x=(index % 3) - 1,
                light=(index % 5) - 2,
            ),
            index,
            index / 10,
        )
        if result and result.transition:
            transitions.append(result.transition)
    detector.finish(41, 4.1)
    assert "pre_alert" not in transitions
    assert "confirmed_shift" not in transitions


def test_hard_scene_cut_rewarms_without_shift_alert() -> None:
    config = _config()
    config.scene_reset_failures = 3
    detector = PieceShiftDetector(
        config,
        MaskSpec(bed_polygon=[(8, 8), (311, 8), (311, 231), (8, 231)]),
    )
    rng = np.random.default_rng(91)
    scene_b = rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.circle(scene_b, (70, 65), 28, (20, 210, 210), -1)
    transitions: list[str] = []
    for index in range(40):
        frame = _frame() if index < 15 else scene_b.copy()
        result = detector.process(frame, index, index / 10)
        if result and result.transition:
            transitions.append(result.transition)
    detector.finish(39, 3.9)
    assert detector.scene_resets >= 1
    assert "pre_alert" not in transitions
    assert "confirmed_shift" not in transitions


def test_abrupt_contact_loss_confirms_but_does_not_auto_pause() -> None:
    config = _config()
    config.alert_arming_seconds = 0.2
    config.contact_loss_min_motion_px = 3.0
    config.contact_loss_min_flow_coherence = 0.30
    config.contact_loss_min_pair_balance = 0.05
    config.contact_loss_min_seed_change_ratio = 0.02
    config.contact_loss_min_score = 0.38
    config.contact_loss_confirm_hits = 2
    detector = PieceShiftDetector(
        config,
        MaskSpec(
            bed_polygon=[(8, 8), (311, 8), (311, 231), (8, 231)],
            part_seed_polygons=[[(120, 87), (197, 87), (197, 153), (120, 153)]],
        ),
    )
    transitions: list[tuple[str, int]] = []
    safety_states: list[bool] = []
    onset = 22
    for index in range(38):
        shift = 0 if index < onset else 36
        result = detector.process(
            _frame(shift_x=shift),
            index,
            index / 10,
            external_suspicion=index >= onset,
            external_trigger=index == onset,
        )
        if result is not None:
            safety_states.append(result.safety.auto_pause_eligible)
            if result.transition:
                transitions.append((result.transition, index))
    detector.finish(37, 3.7)

    pre = next(frame for name, frame in transitions if name == "pre_alert")
    confirmed = next(frame for name, frame in transitions if name == "confirmed_shift")
    assert onset <= pre < confirmed <= onset + 3
    assert detector.events[0].trigger_type == "contact_loss"
    assert detector.events[0].status == "confirmed_shift"
    assert not any(safety_states)


def test_confirmed_shift_stays_latched_and_is_not_counted_twice() -> None:
    config = _config()
    config.alert_arming_seconds = 0.2
    config.contact_loss_min_motion_px = 3.0
    config.contact_loss_min_flow_coherence = 0.30
    config.contact_loss_min_pair_balance = 0.05
    config.contact_loss_min_seed_change_ratio = 0.02
    config.contact_loss_min_score = 0.38
    config.contact_loss_confirm_hits = 2
    detector = PieceShiftDetector(
        config,
        MaskSpec(
            bed_polygon=[(8, 8), (311, 8), (311, 231), (8, 231)],
            part_seed_polygons=[[(120, 87), (197, 87), (197, 153), (120, 153)]],
        ),
    )
    confirmed_transitions = 0
    for index in range(70):
        if index < 22:
            shift = 0
        elif index < 46:
            shift = 36
        else:
            shift = 58
        result = detector.process(
            _frame(shift_x=shift),
            index,
            index / 10,
            external_suspicion=index in (22, 46),
            external_trigger=index in (22, 46),
        )
        if result is not None and result.transition == "confirmed_shift":
            confirmed_transitions += 1
    detector.finish(69, 6.9)

    assert confirmed_transitions == 1
    assert len(detector.events) == 1
    assert detector.events[0].confirmed_latched
    assert detector.events[0].status == "confirmed_shift"
