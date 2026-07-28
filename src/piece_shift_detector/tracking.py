from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Protocol, TypeVar

from .config import DetectorConfig


class TrackableCandidate(Protocol):
    bbox: tuple[int, int, int, int] | None
    score: float
    track_id: int
    track_age_frames: int
    track_continuity: float
    centroid_x: float
    centroid_y: float
    part_seed_index: int | None


CandidateT = TypeVar("CandidateT", bound=TrackableCandidate)


@dataclass(slots=True)
class _Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    center_x: float
    center_y: float
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    age: int = 1
    hits: int = 1
    consecutive_hits: int = 1
    missed: int = 0
    last_frame_index: int = 0
    part_seed_index: int | None = None

    @property
    def continuity(self) -> float:
        observed = self.hits / max(1, self.age)
        maturity = min(1.0, self.consecutive_hits / 3.0)
        return float(0.55 * observed + 0.45 * maturity)


class TemporalObjectTracker:
    """Associate object-like change masses across frames.

    This is deliberately lightweight: the detector still owns the optical-flow
    evidence, while this tracker prevents votes from unrelated contours being
    combined into one event.
    """

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(
        self,
        candidates: list[CandidateT],
        frame_index: int,
        *,
        preferred_track_id: int | None = None,
    ) -> CandidateT | None:
        valid = [candidate for candidate in candidates if candidate.bbox is not None]
        for track in self._tracks.values():
            track.age += 1
            track.missed += 1

        assignments: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for candidate_index, candidate in enumerate(valid):
                assert candidate.bbox is not None
                cost = self._association_cost(
                    track,
                    candidate.bbox,
                    candidate.part_seed_index,
                    frame_index,
                )
                if cost is not None:
                    if (
                        preferred_track_id is not None
                        and track_id == preferred_track_id
                    ):
                        cost -= 0.30
                    assignments.append((cost, track_id, candidate_index))

        assigned_tracks: set[int] = set()
        assigned_candidates: set[int] = set()
        for _, track_id, candidate_index in sorted(assignments):
            if track_id in assigned_tracks or candidate_index in assigned_candidates:
                continue
            track = self._tracks[track_id]
            candidate = valid[candidate_index]
            assert candidate.bbox is not None
            self._update_track(
                track,
                candidate.bbox,
                candidate.part_seed_index,
                frame_index,
            )
            self._annotate(candidate, track)
            assigned_tracks.add(track_id)
            assigned_candidates.add(candidate_index)

        for candidate_index, candidate in enumerate(valid):
            if candidate_index in assigned_candidates:
                continue
            assert candidate.bbox is not None
            x, y, width, height = candidate.bbox
            center_x = x + width / 2.0
            center_y = y + height / 2.0
            track = _Track(
                track_id=self._next_id,
                bbox=candidate.bbox,
                center_x=center_x,
                center_y=center_y,
                last_frame_index=frame_index,
                part_seed_index=candidate.part_seed_index,
            )
            self._next_id += 1
            self._tracks[track.track_id] = track
            self._annotate(candidate, track)

        for track_id, track in self._tracks.items():
            if (
                track_id not in assigned_tracks
                and track.last_frame_index != frame_index
            ):
                track.consecutive_hits = 0

        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if track.missed > self.config.track_max_missed
        ]
        for track_id in expired:
            del self._tracks[track_id]

        if not valid:
            return None

        def rank(candidate: CandidateT) -> float:
            continuity = candidate.track_continuity
            preference = (
                0.16
                if preferred_track_id is not None
                and candidate.track_id == preferred_track_id
                else 0.0
            )
            return (
                candidate.score
                + self.config.track_continuity_bonus * continuity
                + preference
            )

        return max(valid, key=rank)

    def _association_cost(
        self,
        track: _Track,
        bbox: tuple[int, int, int, int],
        part_seed_index: int | None,
        frame_index: int,
    ) -> float | None:
        elapsed = max(1, frame_index - track.last_frame_index)
        predicted_x = track.center_x + track.velocity_x * elapsed
        predicted_y = track.center_y + track.velocity_y * elapsed
        x, y, width, height = bbox
        center_x = x + width / 2.0
        center_y = y + height / 2.0
        center_distance = hypot(center_x - predicted_x, center_y - predicted_y)
        scale = max(
            1.0,
            hypot(
                max(width, track.bbox[2]),
                max(height, track.bbox[3]),
            ),
        )
        normalized_distance = center_distance / scale
        overlap = _iou(track.bbox, bbox)
        same_physical_seed = bool(
            track.part_seed_index is not None
            and part_seed_index is not None
            and track.part_seed_index == part_seed_index
        )
        if (
            track.part_seed_index is not None
            and part_seed_index is not None
            and track.part_seed_index != part_seed_index
        ):
            return None
        if (
            overlap < self.config.track_min_iou
            and normalized_distance > self.config.track_max_center_distance_ratio
            and not (
                same_physical_seed
                and normalized_distance
                <= self.config.track_max_center_distance_ratio * 2.5
            )
        ):
            return None
        cost = 0.58 * normalized_distance + 0.42 * (1.0 - overlap)
        if same_physical_seed:
            cost *= 0.30
        return float(cost)

    @staticmethod
    def _update_track(
        track: _Track,
        bbox: tuple[int, int, int, int],
        part_seed_index: int | None,
        frame_index: int,
    ) -> None:
        x, y, width, height = bbox
        center_x = x + width / 2.0
        center_y = y + height / 2.0
        elapsed = max(1, frame_index - track.last_frame_index)
        measured_vx = (center_x - track.center_x) / elapsed
        measured_vy = (center_y - track.center_y) / elapsed
        track.velocity_x = 0.65 * track.velocity_x + 0.35 * measured_vx
        track.velocity_y = 0.65 * track.velocity_y + 0.35 * measured_vy
        track.center_x = center_x
        track.center_y = center_y
        track.bbox = bbox
        track.hits += 1
        track.consecutive_hits += 1
        track.missed = 0
        track.last_frame_index = frame_index
        if part_seed_index is not None:
            track.part_seed_index = part_seed_index

    @staticmethod
    def _annotate(candidate: CandidateT, track: _Track) -> None:
        candidate.track_id = track.track_id
        candidate.track_age_frames = track.hits
        candidate.track_continuity = track.continuity
        candidate.centroid_x = track.center_x
        candidate.centroid_y = track.center_y


def _iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return float(intersection / max(1, union))
