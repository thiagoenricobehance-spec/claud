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
    quality: float
    phase_response: float
    projected_area_ratio: float
    condition_number: float
    reason: str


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
        phase_response = 0.0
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
                pair[0]
                for pair in pairs
                if len(pair) == 2
                and pair[0].distance < self.config.orb_ratio_test * pair[1].distance
            ]
            matches_count = len(good)
            if matches_count >= self.config.min_feature_matches:
                current_points = np.float32(
                    [keypoints[match.queryIdx].pt for match in good]
                ).reshape(-1, 1, 2)
                reference_points = np.float32(
                    [self.ref_keypoints[match.trainIdx].pt for match in good]
                ).reshape(-1, 1, 2)
                robust_method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
                homography, inliers = cv2.findHomography(
                    current_points,
                    reference_points,
                    robust_method,
                    self.config.ransac_reproj_threshold,
                )
                if inliers is not None:
                    inlier_ratio = float(inliers.mean())

        if homography is None or inlier_ratio < self.config.min_inlier_ratio:
            homography, phase_response = self._translation_fallback(gray)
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
        geometry_ok, projected_area_ratio, condition_number = self._plausible(
            homography, frame.shape[:2]
        )
        method_ok = (
            inlier_ratio >= self.config.min_inlier_ratio
            if method == "orb"
            else phase_response >= self.config.min_phase_response
        )
        ok = bool(
            geometry_ok and error <= self.config.max_registration_error and method_ok
        )
        error_quality = float(
            np.clip(1.0 - error / max(self.config.max_registration_error, 1.0), 0, 1)
        )
        if method == "orb":
            evidence_quality = min(
                1.0,
                0.55 * inlier_ratio / max(self.config.min_inlier_ratio, 0.01)
                + 0.45 * matches_count / max(self.config.min_feature_matches * 2, 1),
            )
        else:
            evidence_quality = float(np.clip(phase_response / 0.35, 0, 1))
        quality = float(
            np.clip(
                0.48 * error_quality
                + 0.42 * evidence_quality
                + 0.10 * float(geometry_ok),
                0,
                1,
            )
        )
        reasons = []
        if not geometry_ok:
            reasons.append("implausible geometry")
        if error > self.config.max_registration_error:
            reasons.append(
                "registration error "
                f"{error:.2f}>{self.config.max_registration_error:.2f}"
            )
        if not method_ok:
            reasons.append(
                "insufficient ORB inliers"
                if method == "orb"
                else "weak phase-correlation response"
            )
        return RegistrationResult(
            frame=aligned,
            homography=homography,
            ok=ok,
            method=method,
            matches=matches_count,
            inlier_ratio=inlier_ratio,
            error=error,
            quality=quality,
            phase_response=phase_response,
            projected_area_ratio=projected_area_ratio,
            condition_number=condition_number,
            reason="; ".join(reasons) if reasons else "registration healthy",
        )

    def _translation_fallback(self, gray: np.ndarray) -> tuple[np.ndarray, float]:
        ref = self.reference_gray.astype(np.float32)
        current = gray.astype(np.float32)
        window = self.mask.astype(np.float32) / 255.0
        ref *= window
        current *= window
        shift, response = cv2.phaseCorrelate(ref, current)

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
        return min(candidates, key=lambda item: item[0])[1], float(response)

    def _plausible(
        self, homography: np.ndarray, shape: tuple[int, int]
    ) -> tuple[bool, float, float]:
        height, width = shape
        corners = np.float32(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        ).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(corners, homography)
        displacement = np.linalg.norm(transformed - corners, axis=2).max()
        diagonal = float(np.hypot(width, height))
        determinant = float(np.linalg.det(homography[:2, :2]))
        source_area = max(1.0, float(width * height))
        projected_area_ratio = float(
            abs(cv2.contourArea(transformed.astype(np.float32))) / source_area
        )
        affine = homography[:2, :2]
        condition_number = float(np.linalg.cond(affine))
        finite = bool(
            np.isfinite(homography).all()
            and np.isfinite(projected_area_ratio)
            and np.isfinite(condition_number)
        )
        plausible = bool(
            finite
            and 0.65 <= abs(determinant) <= 1.45
            and displacement <= diagonal * self.config.max_corner_displacement_ratio
            and self.config.min_projected_area_ratio
            <= projected_area_ratio
            <= self.config.max_projected_area_ratio
            and condition_number <= self.config.max_homography_condition
        )
        return plausible, projected_area_ratio, condition_number


def _masked_median_error(
    first: np.ndarray, second: np.ndarray, mask: np.ndarray
) -> float:
    values = cv2.absdiff(first, second)[mask > 0]
    if values.size == 0:
        return float("inf")
    return float(np.median(values))
