import unittest

import cv2
import numpy as np

from app.retouch.smoothing import smooth_skin


class SmoothingTests(unittest.TestCase):
    def test_zero_strength_is_identity_copy(self):
        image = np.full((32, 32, 3), 120, dtype=np.uint8)
        mask = np.full((32, 32), 255, dtype=np.uint8)
        output = smooth_skin(image, mask, strength=0.0)
        self.assertTrue(np.array_equal(output, image))
        self.assertIsNot(output, image)

    def test_empty_mask_is_identity(self):
        image = np.full((32, 32, 3), 120, dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        output = smooth_skin(image, mask)
        self.assertTrue(np.array_equal(output, image))

    def test_guided_filter_preserves_pixels_outside_skin_mask(self):
        if not hasattr(cv2, "ximgproc") or not hasattr(cv2.ximgproc, "guidedFilter"):
            self.fail("CI must install opencv-contrib-python with ximgproc")
        rng = np.random.default_rng(42)
        image = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[16:48, 16:48] = 255
        output = smooth_skin(image, mask, strength=0.8, texture_keep=0.2)
        outside = mask == 0
        self.assertTrue(np.array_equal(output[outside], image[outside]))
        self.assertEqual(output.shape, image.shape)
        self.assertEqual(output.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
