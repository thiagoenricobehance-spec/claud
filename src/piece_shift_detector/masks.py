from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


Point = tuple[int, int]
Rect = tuple[int, int, int, int]


@dataclass(slots=True)
class MaskSpec:
    """Bed ROI and nuisance exclusions in source-frame coordinates."""

    bed_polygon: list[Point] | None = None
    registration_polygon: list[Point] | None = None
    ignore_rects: list[Rect] = field(default_factory=list)

    @classmethod
    def from_json(cls, path: str | Path) -> "MaskSpec":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            bed_polygon=_points(raw.get("bed_polygon")),
            registration_polygon=_points(raw.get("registration_polygon")),
            ignore_rects=[tuple(map(int, rect)) for rect in raw.get("ignore_rects", [])],
        )

    def scaled(self, scale: float) -> "MaskSpec":
        def scale_points(points: list[Point] | None) -> list[Point] | None:
            if points is None:
                return None
            return [(round(x * scale), round(y * scale)) for x, y in points]

        return MaskSpec(
            bed_polygon=scale_points(self.bed_polygon),
            registration_polygon=scale_points(self.registration_polygon),
            ignore_rects=[
                tuple(round(value * scale) for value in rect) for rect in self.ignore_rects
            ],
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

        if self.registration_polygon:
            registration = np.zeros_like(roi)
            cv2.fillPoly(
                registration,
                [np.asarray(self.registration_polygon, np.int32)],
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
        return roi, registration, ignore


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

