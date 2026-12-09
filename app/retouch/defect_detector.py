from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class DefectResult:
    mask: np.ndarray
    small_mask: np.ndarray
    large_mask: np.ndarray
    components: list[tuple[int, int, int, int, int]]


class DefectDetector:
    """Skin-constrained multi-scale Difference-of-Gaussians detector."""

    def __init__(
        self,
        sigma_pairs: tuple[tuple[float, float], ...] = ((1.0, 4.0), (4.0, 12.0)),
        min_area: int = 5,
        max_area: int = 800,
        small_defect_max_area: int = 25,
    ) -> None:
        self.sigma_pairs = sigma_pairs
        self.min_area = min_area
        self.max_area = max_area
        self.small_defect_max_area = small_defect_max_area

    @staticmethod
    def _robust_threshold(values: np.ndarray, sensitivity: float) -> float:
        if values.size == 0:
            return float("inf")
        median = float(np.median(values))
        sigma = float(np.sqrt(np.mean(np.square(values - median))))
        return median + sensitivity * max(sigma, 1e-6)

    def detect(
        self, bgr_image: np.ndarray, skin_mask: np.ndarray, sensitivity: float = 3.0,
        area_scale: float = 1.0,
    ) -> DefectResult:
        if bgr_image is None or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
            raise ValueError("Expected a BGR image.")
        if skin_mask.shape != bgr_image.shape[:2]:
            raise ValueError("Skin mask dimensions must match the image.")
        if not 2.0 <= sensitivity <= 4.5:
            raise ValueError("Sensitivity must be between 2.0 and 4.5.")
        if area_scale <= 0:
            raise ValueError("Area scale must be positive.")

        min_area = max(1, int(round(self.min_area * area_scale * area_scale)))
        max_area = max(min_area + 1, int(round(self.max_area * area_scale * area_scale)))
        small_max_area = max(min_area, int(round(
            self.small_defect_max_area * area_scale * area_scale
        )))

        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        skin = skin_mask >= 128
        if not np.any(skin):
            empty = np.zeros(gray.shape, dtype=np.uint8)
            return DefectResult(empty, empty.copy(), empty.copy(), [])

        combined = np.zeros(gray.shape, dtype=np.uint8)
        for sigma1, sigma2 in self.sigma_pairs:
            low = cv2.GaussianBlur(gray, (0, 0), sigma1)
            high = cv2.GaussianBlur(gray, (0, 0), sigma2)
            band = np.abs(low - high)
            threshold = self._robust_threshold(band[skin], sensitivity)
            combined[(band > threshold) & skin] = 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(combined, 8)

        defect = np.zeros(gray.shape, dtype=np.uint8)
        small = np.zeros_like(defect)
        large = np.zeros_like(defect)
        components: list[tuple[int, int, int, int, int]] = []
        for label in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[label])
            if area < min_area:
                continue
            components.append((x, y, w, h, area))
            component = labels == label
            defect[component] = 255
            if area <= small_max_area:
                small[component] = 255
            elif area > max_area:
                large[component] = 255

        return DefectResult(defect, small, large, components)
