import unittest

import numpy as np

from app.retouch.defect_detector import DefectDetector
from app.retouch.heal import heal_small_defects


class Stage2Tests(unittest.TestCase):
    def test_empty_skin_mask_returns_empty_defects(self):
        image = np.full((64, 64, 3), 128, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        result = DefectDetector().detect(image, mask)
        self.assertEqual(int(result.mask.sum()), 0)
        self.assertEqual(int(result.small_mask.sum()), 0)

    def test_heal_empty_mask_is_identity_copy(self):
        image = np.full((32, 32, 3), 100, dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        output = heal_small_defects(image, mask)
        self.assertTrue(np.array_equal(output, image))
        self.assertIsNot(output, image)

    def test_sensitivity_validation(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        mask = np.full((32, 32), 255, dtype=np.uint8)
        with self.assertRaises(ValueError):
            DefectDetector().detect(image, mask, sensitivity=5.0)

    def test_area_scale_must_be_positive(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        mask = np.full((32, 32), 255, dtype=np.uint8)
        with self.assertRaises(ValueError):
            DefectDetector().detect(image, mask, area_scale=0.0)


if __name__ == "__main__":
    unittest.main()
