from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import DetectorConfig


@dataclass(slots=True)
class RegistrationResult:
    frame: np.ndarray
    homography: np.ndarray
    ok: bool
    method: str
    matches: int
    inlier_ratio: float
    error: float


class BedStabilizer:
    """Align frames into bed coordinates using only the static registration mask."""

    def __init__(
        self,
        reference: np.ndarray,
        registration_mask: np.ndarray,
        config: DetectorConfig,
    ) -> None:
        self.reference = reference.copy()
        self.reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        self.mask = registration_mask
        self.config = config
        self.orb = cv2.ORB_create(nfeatures=config.orb_features)
        self.ref_keypoints, self.ref_descriptors = self.orb.detectAndCompute(
            self.reference_gray, self.mask
        )

    def align(self, frame: np.ndarray) -> RegistrationResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray, self.mask)
        homography: np.ndarray | None = None
        matches_count = 0
        inlier_ratio = 0.0
        method = "orb"

        if (
            descriptors is not None
            and self.ref_descriptors is not None
            and len(keypoints) >= self.config.min_feature_matches
            and len(self.ref_keypoints) >= self.config.min_feature_matches
        ):
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
            pairs = matcher.knnMatch(descriptors, self.ref_descriptors, k=2)
            good = [
                first
                for first, second in pairs
                if first.distance < self.config.orb_ratio_test * second.distance
            ]
            matches_count = len(good)
            if matches_count >= self.config.min_feature_matches:
                current_points = np.float32(
                    [keypoints[match.queryIdx].pt for match in good]
                ).reshape(-1, 1, 2)
                reference_points = np.float32(
                    [self.ref_keypoints[match.trainIdx].pt for match in good]
                ).reshape(-1, 1, 2)
                homography, inliers = cv2.findHomography(
                    current_points,
                    reference_points,
                    cv2.RANSAC,
                    self.config.ransac_reproj_threshold,
                )
                if inliers is not None:
                    inlier_ratio = float(inliers.mean())

        if homography is None or inlier_ratio < self.config.min_inlier_ratio:
            homography = self._translation_fallback(gray)
            method = "phase"

        aligned = cv2.warpPerspective(
            frame,
            homography,
            (frame.shape[1], frame.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        error = _masked_median_error(
            cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY),
            self.reference_gray,
            self.mask,
        )
        geometry_ok = self._plausible(homography, frame.shape[:2])
        ok = bool(
            geometry_ok
            and error <= self.config.max_registration_error
            and (method == "phase" or inlier_ratio >= self.config.min_inlier_ratio)
        )
        return RegistrationResult(
            frame=aligned,
            homography=homography,
            ok=ok,
            method=method,
            matches=matches_count,
            inlier_ratio=inlier_ratio,
            error=error,
        )

    def _translation_fallback(self, gray: np.ndarray) -> np.ndarray:
        ref = self.reference_gray.astype(np.float32)
        current = gray.astype(np.float32)
        window = (self.mask.astype(np.float32) / 255.0)
        ref *= window
        current *= window
        shift, _ = cv2.phaseCorrelate(ref, current)

        candidates = []
        for sign in (-1.0, 1.0):
            matrix = np.array(
                [[1.0, 0.0, sign * shift[0]], [0.0, 1.0, sign * shift[1]], [0, 0, 1]],
                dtype=np.float64,
            )
            aligned = cv2.warpPerspective(
                gray,
                matrix,
                (gray.shape[1], gray.shape[0]),
                borderMode=cv2.BORDER_REFLECT,
            )
            candidates.append(
                (_masked_median_error(aligned, self.reference_gray, self.mask), matrix)
            )
        return min(candidates, key=lambda item: item[0])[1]

    def _plausible(self, homography: np.ndarray, shape: tuple[int, int]) -> bool:
        height, width = shape
        corners = np.float32(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        ).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(corners, homography)
        displacement = np.linalg.norm(transformed - corners, axis=2).max()
        diagonal = float(np.hypot(width, height))
        determinant = float(np.linalg.det(homography[:2, :2]))
        return (
            np.isfinite(homography).all()
            and 0.65 <= abs(determinant) <= 1.45
            and displacement <= diagonal * self.config.max_corner_displacement_ratio
        )


def _masked_median_error(
    first: np.ndarray, second: np.ndarray, mask: np.ndarray
) -> float:
    values = cv2.absdiff(first, second)[mask > 0]
    if values.size == 0:
        return float("inf")
    return float(np.median(values))

