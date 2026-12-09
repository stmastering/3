import unittest

import numpy as np

from app.detection.face_crop import FaceCrop
from app.parsing.skin_mask import build_skin_mask


class FakeParser:
    def parse(self, crop):
        # 0 background, 1 skin, 2 eyebrow (must be excluded), 10 nose.
        labels = np.zeros(crop.shape[:2], dtype=np.uint8)
        labels[2:8, 2:8] = 1
        labels[4:6, 4:6] = 2
        labels[8:10, 8:10] = 10
        return labels


class Stage1MaskTests(unittest.TestCase):
    def test_face_crop_adds_context_and_clips_to_frame(self):
        image = np.zeros((100, 120, 3), dtype=np.uint8)
        crop = FaceCrop.from_bbox(image, (10, 20, 50, 60), margin=0.5)
        self.assertEqual(crop.bounds, (0, 0, 70, 80))
        self.assertEqual(crop.image.shape[:2], (80, 70))

    def test_skin_mask_is_placed_in_full_frame(self):
        image = np.zeros((40, 50, 3), dtype=np.uint8)
        crop = FaceCrop.from_bbox(image, (10, 10, 30, 30), margin=0.0)
        mask = build_skin_mask(
            image.shape, crop, FakeParser(), skin_classes=(1, 10, 14),
            feather_sigma=0.0
        )
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(int(mask[0, 0]), 0)
        self.assertEqual(int(mask[14, 14]), 0)  # eyebrow label 2 excluded
        self.assertEqual(int(mask[13, 13]), 255)  # skin label 1 included
        self.assertEqual(int(mask[18, 18]), 255)  # nose label 10 included


if __name__ == "__main__":
    unittest.main()
