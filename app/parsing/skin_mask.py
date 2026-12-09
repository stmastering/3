from __future__ import annotations

import cv2
import numpy as np

from app.detection.face_crop import FaceCrop
from app.parsing.face_parser import FaceParser


def build_skin_mask(
    image_shape: tuple[int, ...],
    face_crop: FaceCrop,
    parser: FaceParser,
    skin_classes: tuple[int, ...] = (1, 10, 14),
    feather_sigma: float = 5.0,
) -> np.ndarray:
    """Return uint8 full-frame mask (0..255), preserving only skin/nose/neck.

    The parser works only on the context crop. The result is resized back to
    crop coordinates and placed into a full-frame mask. All non-skin classes,
    including eyes, brows, lips, hair, glasses/accessories and clothing, stay 0.
    """
    full_h, full_w = image_shape[:2]
    left, top, right, bottom = face_crop.bounds
    if (bottom - top, right - left) != face_crop.image.shape[:2]:
        raise ValueError("Face crop bounds do not match crop dimensions.")

    labels = parser.parse(face_crop.image)
    binary = np.isin(labels, np.asarray(skin_classes, dtype=labels.dtype))
    crop_mask = binary.astype(np.uint8) * 255

    # Fill tiny holes in the segmented skin, without expanding into other classes.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    crop_mask = cv2.morphologyEx(crop_mask, cv2.MORPH_CLOSE, kernel)
    if feather_sigma > 0:
        ksize = max(3, int(round(feather_sigma * 6)) | 1)
        crop_mask = cv2.GaussianBlur(crop_mask, (ksize, ksize), feather_sigma)

    full_mask = np.zeros((full_h, full_w), dtype=np.uint8)
    full_mask[top:bottom, left:right] = crop_mask
    return full_mask
