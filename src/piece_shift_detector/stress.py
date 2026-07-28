from __future__ import annotations

from dataclasses import dataclass
from math import sin

import cv2
import numpy as np


@dataclass(slots=True, frozen=True)
class StressProfile:
    """Deterministic acquisition perturbations used for metamorphic testing."""

    name: str
    translation_ratio: float = 0.0
    rotation_deg: float = 0.0
    perspective_ratio: float = 0.0
    gain_amplitude: float = 0.0
    bias_amplitude: float = 0.0
    red_cast_amplitude: float = 0.0
    blur_kernel: int = 0
    noise_sigma: float = 0.0
    jpeg_quality: int = 100


PROFILES: dict[str, StressProfile] = {
    "none": StressProfile("none"),
    "camera_jitter": StressProfile(
        "camera_jitter",
        translation_ratio=0.006,
        rotation_deg=0.28,
    ),
    "bed_perspective": StressProfile(
        "bed_perspective",
        translation_ratio=0.003,
        rotation_deg=0.16,
        perspective_ratio=0.0022,
    ),
    "light_flicker": StressProfile(
        "light_flicker",
        gain_amplitude=0.16,
        bias_amplitude=13.0,
    ),
    "red_cast": StressProfile(
        "red_cast",
        gain_amplitude=0.07,
        red_cast_amplitude=0.30,
    ),
    "blur_compression": StressProfile(
        "blur_compression",
        blur_kernel=3,
        noise_sigma=1.8,
        jpeg_quality=58,
    ),
    "combined_conservative": StressProfile(
        "combined_conservative",
        translation_ratio=0.0035,
        rotation_deg=0.18,
        perspective_ratio=0.0012,
        gain_amplitude=0.09,
        bias_amplitude=7.0,
        red_cast_amplitude=0.10,
        blur_kernel=3,
        noise_sigma=1.2,
        jpeg_quality=70,
    ),
}


def get_stress_profile(name: str) -> StressProfile:
    try:
        return PROFILES[name]
    except KeyError as error:
        choices = ", ".join(sorted(PROFILES))
        raise ValueError(
            f"Unknown stress profile {name!r}; choose: {choices}"
        ) from error


def apply_stress(
    frame: np.ndarray,
    frame_index: int,
    profile: StressProfile,
) -> np.ndarray:
    """Apply a repeatable, time-varying perturbation without changing timing."""

    if profile.name == "none":
        return frame
    height, width = frame.shape[:2]
    diagonal = float(np.hypot(width, height))
    phase_a = frame_index * 0.731
    phase_b = frame_index * 0.413 + 1.7
    output = frame

    if (
        profile.translation_ratio
        or profile.rotation_deg
        or profile.perspective_ratio
    ):
        dx = profile.translation_ratio * diagonal * sin(phase_a)
        dy = profile.translation_ratio * diagonal * 0.72 * sin(phase_b)
        angle = profile.rotation_deg * sin(frame_index * 0.277 + 0.4)
        affine = cv2.getRotationMatrix2D(
            (width / 2.0, height / 2.0),
            angle,
            1.0,
        )
        affine[:, 2] += (dx, dy)
        matrix = np.eye(3, dtype=np.float32)
        matrix[:2, :] = affine
        if profile.perspective_ratio:
            amount = profile.perspective_ratio * sin(frame_index * 0.193 + 0.9)
            matrix[2, 0] = amount / max(width, 1)
            matrix[2, 1] = -0.7 * amount / max(height, 1)
        output = cv2.warpPerspective(
            output,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    if (
        profile.gain_amplitude
        or profile.bias_amplitude
        or profile.red_cast_amplitude
    ):
        values = output.astype(np.float32)
        gain = 1.0 + profile.gain_amplitude * sin(frame_index * 0.173 + 0.2)
        bias = profile.bias_amplitude * sin(frame_index * 0.119 + 1.1)
        values = values * gain + bias
        red_cast = profile.red_cast_amplitude * (
            0.5 + 0.5 * sin(frame_index * 0.097 + 0.6)
        )
        values[:, :, 2] *= 1.0 + red_cast
        values[:, :, 0] *= 1.0 - 0.45 * red_cast
        output = np.clip(values, 0, 255).astype(np.uint8)

    if profile.blur_kernel >= 3:
        kernel = profile.blur_kernel
        if kernel % 2 == 0:
            kernel += 1
        output = cv2.GaussianBlur(output, (kernel, kernel), 0)

    if profile.noise_sigma > 0:
        rng = np.random.default_rng(0x5EED + frame_index)
        noise = rng.normal(0, profile.noise_sigma, output.shape).astype(np.float32)
        output = np.clip(output.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if profile.jpeg_quality < 100:
        ok, encoded = cv2.imencode(
            ".jpg",
            output,
            [cv2.IMWRITE_JPEG_QUALITY, profile.jpeg_quality],
        )
        if ok:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is not None:
                output = decoded
    return output
