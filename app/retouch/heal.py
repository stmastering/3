from __future__ import annotations

import cv2
import numpy as np


def heal_small_defects(
    bgr_image: np.ndarray,
    small_defect_mask: np.ndarray,
    radius: float = 3.0,
    dilation_size: int = 3,
    feather_sigma: float = 2.0,
) -> np.ndarray:
    """Heal small blemishes with Telea and softly composite over the original."""
    if bgr_image is None or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError("Expected a BGR image.")
    if small_defect_mask.shape != bgr_image.shape[:2]:
        raise ValueError("Defect mask dimensions must match the image.")
    if radius <= 0:
        raise ValueError("Inpaint radius must be positive.")
    binary = (small_defect_mask > 0).astype(np.uint8) * 255
    if not np.any(binary):
        return bgr_image.copy()

    size = max(1, int(dilation_size))
    if size % 2 == 0:
        size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    inpaint_mask = cv2.dilate(binary, kernel, iterations=1)
    healed = cv2.inpaint(bgr_image, inpaint_mask, radius, cv2.INPAINT_TELEA)

    if feather_sigma > 0:
        ksize = max(3, int(round(feather_sigma * 6)) | 1)
        alpha = cv2.GaussianBlur(binary, (ksize, ksize), feather_sigma)
        alpha = alpha.astype(np.float32)[..., None] / 255.0
        return np.clip(
            bgr_image.astype(np.float32) * (1.0 - alpha)
            + healed.astype(np.float32) * alpha, 0, 255
        ).astype(np.uint8)
    return healed
