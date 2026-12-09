from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class FaceCrop:
    image: np.ndarray
    # (left, top, right, bottom) in source-image coordinates.
    bounds: tuple[int, int, int, int]
    # Original detector box, also in source-image coordinates.
    face_bbox: tuple[int, int, int, int]

    @classmethod
    def from_bbox(
        cls, image: np.ndarray, bbox: tuple[int, int, int, int], margin: float = 0.5
    ) -> "FaceCrop":
        if image is None or image.ndim not in (2, 3):
            raise ValueError("Expected a valid image array.")
        height, width = image.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x, pad_y = int(round(bw * margin)), int(round(bh * margin))
        left, top = max(0, x1 - pad_x), max(0, y1 - pad_y)
        right, bottom = min(width, x2 + pad_x), min(height, y2 + pad_y)
        if right <= left or bottom <= top:
            raise ValueError("Face bounding box is outside the image.")
        return cls(
            image=image[top:bottom, left:right].copy(),
            bounds=(left, top, right, bottom),
            face_bbox=(x1, y1, x2, y2),
        )
