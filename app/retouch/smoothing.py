from __future__ import annotations

import cv2
import numpy as np


def smooth_skin(
    bgr_image: np.ndarray,
    skin_mask: np.ndarray,
    strength: float = 0.6,
    texture_keep: float = 0.45,
    radius: int = 12,
    eps: float = 0.0004,
) -> np.ndarray:
    """Guided-filter low/high-frequency blend, restricted to the skin mask.

    strength: blend amount inside the skin mask, 0..1.
    texture_keep: fraction of original high-frequency detail restored, 0..1.
    """
    if bgr_image is None or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError("Expected a BGR image.")
    if skin_mask.shape != bgr_image.shape[:2]:
        raise ValueError("Skin mask dimensions must match the image.")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("Strength must be between 0 and 1.")
    if not 0.0 <= texture_keep <= 1.0:
        raise ValueError("Texture keep must be between 0 and 1.")
    if radius < 1 or eps <= 0:
        raise ValueError("Guided filter radius and epsilon must be positive.")
    if strength == 0.0 or not np.any(skin_mask):
        return bgr_image.copy()
    if not hasattr(cv2, "ximgproc") or not hasattr(cv2.ximgproc, "guidedFilter"):
        raise RuntimeError(
            "OpenCV ximgproc.guidedFilter is unavailable. "
            "Install the pinned opencv-contrib-python package."
        )

    source = bgr_image.astype(np.float32) / 255.0
    # OpenCV guidedFilter supports multi-channel source and guidance.
    low = cv2.ximgproc.guidedFilter(
        guide=source, src=source, radius=int(radius), eps=float(eps)
    )
    detail = source - low
    smoothed = low + detail * (1.0 - texture_keep)

    alpha = (skin_mask.astype(np.float32) / 255.0) * strength
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    output = source * (1.0 - alpha) + smoothed * alpha
    return np.clip(output * 255.0, 0, 255).astype(np.uint8)
