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
    patch_count: int
    patch_valid_count: int
    patch_consensus: float
    patch_error_p90: float
    patch_errors: tuple[float, ...]
    reason: str


@dataclass(slots=True, frozen=True)
class _RegistrationCandidate:
    matrix: np.ndarray
    method: str
    matches: int
    inlier_ratio: float
    phase_response: float


@dataclass(slots=True, frozen=True)
class _EvaluatedCandidate:
    candidate: _RegistrationCandidate
    ok: bool
    error: float
    quality: float
    projected_area_ratio: float
    condition_number: float
    patch_valid_count: int
    patch_consensus: float
    patch_error_p90: float
    patch_errors: tuple[float, ...]
    reason: str


class BedStabilizer:
    """Align frames into bed coordinates using only the static registration mask."""

    def __init__(
        self,
        reference: np.ndarray,
        registration_mask: np.ndarray,
        config: DetectorConfig,
        registration_patches: list[np.ndarray] | None = None,
    ) -> None:
        self.reference = reference.copy()
        self.reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        self.mask = registration_mask
        self.patches = [
            patch.copy()
            for patch in (registration_patches or [registration_mask])
            if np.count_nonzero(patch) > 0
        ] or [registration_mask.copy()]
        self.config = config
        self.orb = cv2.ORB_create(nfeatures=config.orb_features)
        self.ref_keypoints, self.ref_descriptors = self.orb.detectAndCompute(
            self.reference_gray, self.mask
        )

    def align(self, frame: np.ndarray) -> RegistrationResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray, self.mask)
        candidates: list[_RegistrationCandidate] = []
        matches_count = 0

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
                if homography is not None and inliers is not None:
                    candidates.append(
                        _RegistrationCandidate(
                            matrix=homography,
                            method="orb_homography",
                            matches=matches_count,
                            inlier_ratio=float(inliers.mean()),
                            phase_response=0.0,
                        )
                    )
                affine, affine_inliers = cv2.estimateAffinePartial2D(
                    current_points.reshape(-1, 2),
                    reference_points.reshape(-1, 2),
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.config.ransac_reproj_threshold,
                    maxIters=3000,
                    confidence=0.995,
                    refineIters=10,
                )
                if affine is not None and affine_inliers is not None:
                    affine_h = np.eye(3, dtype=np.float64)
                    affine_h[:2, :] = affine
                    candidates.append(
                        _RegistrationCandidate(
                            matrix=affine_h,
                            method="orb_affine",
                            matches=matches_count,
                            inlier_ratio=float(affine_inliers.mean()),
                            phase_response=0.0,
                        )
                    )

        phase_matrix, phase_response = self._translation_fallback(gray)
        candidates.append(
            _RegistrationCandidate(
                matrix=phase_matrix,
                method="phase",
                matches=0,
                inlier_ratio=0.0,
                phase_response=phase_response,
            )
        )
        evaluated = [
            self._evaluate(candidate, gray, frame.shape[:2]) for candidate in candidates
        ]
        selected = max(
            evaluated,
            key=lambda item: (
                item.ok,
                item.quality - self._complexity_penalty(item.candidate.method),
                -item.error,
            ),
        )
        candidate = selected.candidate
        aligned = cv2.warpPerspective(
            frame,
            candidate.matrix,
            (frame.shape[1], frame.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        return RegistrationResult(
            frame=aligned,
            homography=candidate.matrix,
            ok=selected.ok,
            method=candidate.method,
            matches=candidate.matches,
            inlier_ratio=candidate.inlier_ratio,
            error=selected.error,
            quality=selected.quality,
            phase_response=candidate.phase_response,
            projected_area_ratio=selected.projected_area_ratio,
            condition_number=selected.condition_number,
            patch_count=len(self.patches),
            patch_valid_count=selected.patch_valid_count,
            patch_consensus=selected.patch_consensus,
            patch_error_p90=selected.patch_error_p90,
            patch_errors=selected.patch_errors,
            reason=selected.reason,
        )

    def _complexity_penalty(self, method: str) -> float:
        if method == "orb_homography":
            return self.config.registration_homography_complexity_penalty
        if method == "phase":
            return self.config.registration_phase_complexity_penalty
        return 0.0

    def _evaluate(
        self,
        candidate: _RegistrationCandidate,
        gray: np.ndarray,
        shape: tuple[int, int],
    ) -> _EvaluatedCandidate:
        aligned = cv2.warpPerspective(
            gray,
            candidate.matrix,
            (gray.shape[1], gray.shape[0]),
            borderMode=cv2.BORDER_REFLECT,
        )
        normalized = _photometric_match_gray(
            aligned,
            self.reference_gray,
            self.mask,
        )
        error = _masked_median_error(
            normalized,
            self.reference_gray,
            self.mask,
        )
        patch_errors = tuple(
            _masked_median_error(normalized, self.reference_gray, patch)
            for patch in self.patches
        )
        patch_valid_count = sum(
            value <= self.config.max_registration_patch_error
            for value in patch_errors
        )
        patch_consensus = float(patch_valid_count / max(1, len(patch_errors)))
        patch_error_p90 = float(np.percentile(patch_errors, 90))
        geometry_ok, projected_area_ratio, condition_number = self._plausible(
            candidate.matrix, shape
        )
        feature_method = candidate.method.startswith("orb_")
        method_ok = (
            candidate.inlier_ratio >= self.config.min_inlier_ratio
            if feature_method
            else candidate.phase_response >= self.config.min_phase_response
        )
        patches_ok = (
            patch_consensus >= self.config.min_registration_patch_consensus
        )
        ok = bool(
            geometry_ok
            and error <= self.config.max_registration_error
            and method_ok
            and patches_ok
        )
        error_quality = float(
            np.clip(1.0 - error / max(self.config.max_registration_error, 1.0), 0, 1)
        )
        if feature_method:
            evidence_quality = min(
                1.0,
                0.55 * candidate.inlier_ratio / max(self.config.min_inlier_ratio, 0.01)
                + 0.45
                * candidate.matches
                / max(self.config.min_feature_matches * 2, 1),
            )
        else:
            evidence_quality = float(np.clip(candidate.phase_response / 0.35, 0, 1))
        quality = float(
            np.clip(
                0.42 * error_quality
                + 0.36 * evidence_quality
                + 0.10 * float(geometry_ok)
                + 0.12 * patch_consensus,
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
                if feature_method
                else "weak phase-correlation response"
            )
        if not patches_ok:
            reasons.append(
                "bed patch consensus "
                f"{patch_consensus:.2f}<"
                f"{self.config.min_registration_patch_consensus:.2f}"
            )
        return _EvaluatedCandidate(
            candidate=candidate,
            ok=ok,
            error=error,
            quality=quality,
            projected_area_ratio=projected_area_ratio,
            condition_number=condition_number,
            patch_valid_count=patch_valid_count,
            patch_consensus=patch_consensus,
            patch_error_p90=patch_error_p90,
            patch_errors=patch_errors,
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


def _photometric_match_gray(
    current: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Remove robust global gain/bias before judging geometric alignment."""

    selected = mask > 0
    if not np.any(selected):
        return current
    current_float = current.astype(np.float32)
    current_values = current_float[selected]
    reference_values = reference.astype(np.float32)[selected]
    current_median = float(np.median(current_values))
    reference_median = float(np.median(reference_values))
    current_mad = float(np.median(np.abs(current_values - current_median)))
    reference_mad = float(np.median(np.abs(reference_values - reference_median)))
    gain = float(
        np.clip(
            (reference_mad + 3.0) / (current_mad + 3.0),
            0.55,
            1.80,
        )
    )
    return np.clip(
        (current_float - current_median) * gain + reference_median,
        0,
        255,
    ).astype(np.uint8)
