from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import DetectorConfig


@dataclass(slots=True, frozen=True)
class FrameQuality:
    """Auditable acquisition-quality measurements for one stabilized frame."""

    ok: bool
    score: float
    laplacian_variance: float
    contrast_std: float
    brightness_median: float
    dark_ratio: float
    bright_ratio: float
    illumination_delta: float
    chroma_delta: float
    duplicate_mean_delta: float
    reason: str


def measure_frame_quality(
    current: np.ndarray,
    previous: np.ndarray | None,
    roi: np.ndarray,
    stable_mask: np.ndarray,
    config: DetectorConfig,
) -> FrameQuality:
    """Measure blur, exposure, contrast and global photometric discontinuity.

    Duplicate frames are reported but are deliberately not a failure: a static
    printer or a low-rate timelapse can legitimately produce identical frames.
    """

    selected = roi > 0
    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    values = gray[selected]
    if values.size == 0:
        return FrameQuality(
            ok=False,
            score=0.0,
            laplacian_variance=0.0,
            contrast_std=0.0,
            brightness_median=0.0,
            dark_ratio=1.0,
            bright_ratio=1.0,
            illumination_delta=float("inf"),
            chroma_delta=float("inf"),
            duplicate_mean_delta=0.0,
            reason="empty quality ROI",
        )

    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    laplacian_variance = float(np.var(laplacian[selected]))
    contrast_std = float(np.std(values))
    brightness_median = float(np.median(values))
    dark_ratio = float(np.mean(values <= 5))
    bright_ratio = float(np.mean(values >= 250))

    illumination_delta = 0.0
    chroma_delta = 0.0
    duplicate_mean_delta = 0.0
    if previous is not None:
        previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
        stable = stable_mask > 0
        if np.any(stable):
            illumination_delta = float(
                abs(
                    np.median(gray[stable].astype(np.float32))
                    - np.median(previous_gray[stable].astype(np.float32))
                )
            )
            current_lab = cv2.cvtColor(current, cv2.COLOR_BGR2LAB).astype(np.float32)
            previous_lab = cv2.cvtColor(previous, cv2.COLOR_BGR2LAB).astype(np.float32)
            current_chroma = np.median(current_lab[:, :, 1:][stable], axis=0)
            previous_chroma = np.median(previous_lab[:, :, 1:][stable], axis=0)
            chroma_delta = float(np.linalg.norm(current_chroma - previous_chroma))
        duplicate_mean_delta = float(
            np.mean(cv2.absdiff(gray, previous_gray)[selected])
        )

    blur_score = _ramp(
        laplacian_variance,
        config.min_frame_laplacian_variance,
        config.min_frame_laplacian_variance * 8.0,
    )
    contrast_score = _ramp(
        contrast_std,
        config.min_frame_contrast_std,
        config.min_frame_contrast_std * 5.0,
    )
    exposure_score = 1.0 - max(
        dark_ratio / max(config.max_frame_dark_ratio, 1e-6),
        bright_ratio / max(config.max_frame_bright_ratio, 1e-6),
    )
    illumination_score = 1.0 - max(
        illumination_delta / max(config.max_illumination_delta, 1e-6),
        chroma_delta / max(config.max_chroma_delta, 1e-6),
    )
    score = float(
        np.clip(
            0.32 * blur_score
            + 0.28 * contrast_score
            + 0.20 * exposure_score
            + 0.20 * illumination_score,
            0,
            1,
        )
    )
    issues: list[str] = []
    if laplacian_variance < config.min_frame_laplacian_variance:
        issues.append("frame is too blurred")
    if contrast_std < config.min_frame_contrast_std:
        issues.append("frame contrast is too low")
    if dark_ratio > config.max_frame_dark_ratio:
        issues.append("frame is mostly underexposed")
    if bright_ratio > config.max_frame_bright_ratio:
        issues.append("frame is mostly overexposed")
    if illumination_delta > config.max_illumination_delta:
        issues.append("abrupt luminance change")
    if chroma_delta > config.max_chroma_delta:
        issues.append("abrupt colour cast change")
    if score < config.min_frame_quality:
        issues.append(
            f"frame quality {score:.2f}<{config.min_frame_quality:.2f}"
        )
    return FrameQuality(
        ok=not issues,
        score=score,
        laplacian_variance=laplacian_variance,
        contrast_std=contrast_std,
        brightness_median=brightness_median,
        dark_ratio=dark_ratio,
        bright_ratio=bright_ratio,
        illumination_delta=illumination_delta,
        chroma_delta=chroma_delta,
        duplicate_mean_delta=duplicate_mean_delta,
        reason="; ".join(issues) if issues else "frame quality healthy",
    )


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return float(value >= high)
    return float(np.clip((value - low) / (high - low), 0, 1))
