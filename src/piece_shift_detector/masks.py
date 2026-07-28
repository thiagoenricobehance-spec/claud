from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

Point = tuple[int, int]
Rect = tuple[int, int, int, int]


@dataclass(slots=True)
class MetricCalibration:
    """Image-to-bed-plane correspondence for optional millimetre output."""

    image_points: list[Point]
    world_points_mm: list[tuple[float, float]]

    @classmethod
    def from_json(cls, raw: object) -> MetricCalibration | None:
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("metric_calibration must be an object")
        image = _points(raw.get("image_points"))
        world_raw = raw.get("world_points_mm")
        if image is None or not isinstance(world_raw, list):
            raise ValueError(
                "metric_calibration requires image_points and world_points_mm"
            )
        world = [(float(point[0]), float(point[1])) for point in world_raw]
        calibration = cls(image_points=image, world_points_mm=world)
        calibration.validate()
        return calibration

    def validate(self) -> None:
        if len(self.image_points) < 4:
            raise ValueError("metric_calibration needs at least four image points")
        if len(self.image_points) != len(self.world_points_mm):
            raise ValueError(
                "metric_calibration image/world point counts must be equal"
            )

    def scaled(self, scale: float) -> MetricCalibration:
        return MetricCalibration(
            image_points=[
                (round(x * scale), round(y * scale)) for x, y in self.image_points
            ],
            world_points_mm=list(self.world_points_mm),
        )

    def homography(self) -> np.ndarray:
        self.validate()
        matrix, _ = cv2.findHomography(
            np.asarray(self.image_points, dtype=np.float32),
            np.asarray(self.world_points_mm, dtype=np.float32),
            method=0,
        )
        if matrix is None or not np.isfinite(matrix).all():
            raise ValueError("metric_calibration points are geometrically degenerate")
        return matrix


@dataclass(slots=True, frozen=True)
class MaskDiagnostics:
    roi_area_ratio: float
    registration_area_ratio: float
    registration_texture_std: float
    valid: bool
    issues: tuple[str, ...]


@dataclass(slots=True)
class MaskSpec:
    """Bed ROI and nuisance exclusions in source-frame coordinates."""

    profile_id: str | None = None
    bed_polygon: list[Point] | None = None
    registration_polygon: list[Point] | None = None
    registration_polygons: list[list[Point]] = field(default_factory=list)
    ignore_rects: list[Rect] = field(default_factory=list)
    part_seed_polygons: list[list[Point]] = field(default_factory=list)
    metric_calibration: MetricCalibration | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> MaskSpec:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        profile_id = raw.get("profile_id")
        if profile_id is not None and (
            not isinstance(profile_id, str) or not profile_id.strip()
        ):
            raise ValueError("profile_id must be a non-empty string")
        return cls(
            profile_id=profile_id,
            bed_polygon=_points(raw.get("bed_polygon")),
            registration_polygon=_points(raw.get("registration_polygon")),
            registration_polygons=[
                _points(polygon) or []
                for polygon in raw.get("registration_polygons", [])
            ],
            ignore_rects=[
                tuple(map(int, rect)) for rect in raw.get("ignore_rects", [])
            ],
            part_seed_polygons=[
                _points(polygon) or [] for polygon in raw.get("part_seed_polygons", [])
            ],
            metric_calibration=MetricCalibration.from_json(
                raw.get("metric_calibration")
            ),
        )

    def scaled(self, scale: float) -> MaskSpec:
        def scale_points(points: list[Point] | None) -> list[Point] | None:
            if points is None:
                return None
            return [(round(x * scale), round(y * scale)) for x, y in points]

        return MaskSpec(
            profile_id=self.profile_id,
            bed_polygon=scale_points(self.bed_polygon),
            registration_polygon=scale_points(self.registration_polygon),
            registration_polygons=[
                scale_points(polygon) or [] for polygon in self.registration_polygons
            ],
            ignore_rects=[
                tuple(round(value * scale) for value in rect)
                for rect in self.ignore_rects
            ],
            part_seed_polygons=[
                scale_points(polygon) or [] for polygon in self.part_seed_polygons
            ],
            metric_calibration=(
                self.metric_calibration.scaled(scale)
                if self.metric_calibration is not None
                else None
            ),
        )

    def build(
        self,
        shape: tuple[int, int],
        *,
        margin_ratio: float,
        registration_band_ratio: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        height, width = shape
        roi = np.zeros((height, width), dtype=np.uint8)

        if self.bed_polygon:
            cv2.fillPoly(roi, [np.asarray(self.bed_polygon, np.int32)], 255)
        else:
            mx = round(width * margin_ratio)
            my = round(height * margin_ratio)
            cv2.rectangle(roi, (mx, my), (width - mx - 1, height - my - 1), 255, -1)

        ignore = np.zeros_like(roi)
        for x, y, rect_width, rect_height in self.ignore_rects:
            cv2.rectangle(
                ignore,
                (max(0, x), max(0, y)),
                (min(width - 1, x + rect_width), min(height - 1, y + rect_height)),
                255,
                -1,
            )
        roi[ignore > 0] = 0

        explicit_registration = list(self.registration_polygons)
        if self.registration_polygon:
            explicit_registration.append(self.registration_polygon)
        if explicit_registration:
            registration = np.zeros_like(roi)
            for polygon in explicit_registration:
                if len(polygon) < 3:
                    raise ValueError(
                        "registration_polygons entries need at least three points"
                    )
                cv2.fillPoly(
                    registration,
                    [np.asarray(polygon, np.int32)],
                    255,
                )
            registration = cv2.bitwise_and(registration, roi)
        else:
            distance = cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 3)
            band_width = max(12, round(min(height, width) * registration_band_ratio))
            registration = np.where(
                (distance > 1) & (distance <= band_width), 255, 0
            ).astype(np.uint8)

        registration[ignore > 0] = 0
        for polygon in self.part_seed_polygons:
            if len(polygon) < 3:
                raise ValueError(
                    "part_seed_polygons entries need at least three points"
                )
            cv2.fillPoly(registration, [np.asarray(polygon, np.int32)], 0)
        return roi, registration, ignore

    def build_part_seeds(
        self, shape: tuple[int, int], roi: np.ndarray
    ) -> list[np.ndarray]:
        masks: list[np.ndarray] = []
        for polygon in self.part_seed_polygons:
            if len(polygon) < 3:
                raise ValueError(
                    "part_seed_polygons entries need at least three points"
                )
            mask = np.zeros(shape, dtype=np.uint8)
            cv2.fillPoly(mask, [np.asarray(polygon, np.int32)], 255)
            masks.append(cv2.bitwise_and(mask, roi))
        return masks

    def build_registration_patches(
        self,
        shape: tuple[int, int],
        roi: np.ndarray,
        registration: np.ndarray,
    ) -> list[np.ndarray]:
        """Build independently audited bed-reference regions.

        Explicit ``registration_polygons`` remain separate. When only the
        automatic perimeter band is available, it is split into quadrants so a
        moving carriage, reflection, or occluded corner cannot be hidden by the
        aggregate registration error.
        """

        height, width = shape
        explicit = list(self.registration_polygons)
        if self.registration_polygon:
            explicit.append(self.registration_polygon)

        patches: list[np.ndarray] = []
        if explicit:
            for polygon in explicit:
                if len(polygon) < 3:
                    raise ValueError(
                        "registration_polygons entries need at least three points"
                    )
                patch = np.zeros(shape, dtype=np.uint8)
                cv2.fillPoly(patch, [np.asarray(polygon, np.int32)], 255)
                patch = cv2.bitwise_and(patch, registration)
                if np.count_nonzero(patch) >= 16:
                    patches.append(patch)
            return patches or [registration.copy()]

        mid_x = width // 2
        mid_y = height // 2
        for x0, y0, x1, y1 in (
            (0, 0, mid_x, mid_y),
            (mid_x, 0, width, mid_y),
            (0, mid_y, mid_x, height),
            (mid_x, mid_y, width, height),
        ):
            patch = np.zeros(shape, dtype=np.uint8)
            patch[y0:y1, x0:x1] = registration[y0:y1, x0:x1]
            patch = cv2.bitwise_and(patch, roi)
            if np.count_nonzero(patch) >= 16:
                patches.append(patch)
        return patches or [registration.copy()]

    @staticmethod
    def diagnose(
        frame: np.ndarray,
        roi: np.ndarray,
        registration: np.ndarray,
        *,
        min_roi_area_ratio: float,
        max_roi_area_ratio: float,
        min_registration_area_ratio: float,
        min_registration_texture_std: float,
    ) -> MaskDiagnostics:
        pixels = max(1, roi.size)
        roi_ratio = float(np.count_nonzero(roi) / pixels)
        registration_ratio = float(np.count_nonzero(registration) / pixels)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        texture_values = gray[registration > 0]
        texture_std = float(np.std(texture_values)) if texture_values.size else 0.0
        issues: list[str] = []
        if roi_ratio < min_roi_area_ratio:
            issues.append("bed ROI is too small")
        if roi_ratio > max_roi_area_ratio:
            issues.append("bed ROI is too broad")
        if registration_ratio < min_registration_area_ratio:
            issues.append("registration region is too small")
        if texture_std < min_registration_texture_std:
            issues.append("registration region has insufficient texture")
        return MaskDiagnostics(
            roi_area_ratio=roi_ratio,
            registration_area_ratio=registration_ratio,
            registration_texture_std=texture_std,
            valid=not issues,
            issues=tuple(issues),
        )


def parse_polygon(value: str | None) -> list[Point] | None:
    if not value:
        return None
    points: list[Point] = []
    for pair in value.split(";"):
        x, y = pair.split(",", maxsplit=1)
        points.append((int(x.strip()), int(y.strip())))
    if len(points) < 3:
        raise ValueError("ROI polygon needs at least three x,y points")
    return points


def parse_rects(values: Iterable[str]) -> list[Rect]:
    rects: list[Rect] = []
    for value in values:
        parts = [int(part.strip()) for part in value.split(",")]
        if len(parts) != 4:
            raise ValueError("Ignore rectangles use x,y,width,height")
        rects.append(tuple(parts))
    return rects


def _points(values: object) -> list[Point] | None:
    if values is None:
        return None
    return [(int(point[0]), int(point[1])) for point in values]  # type: ignore[index]
