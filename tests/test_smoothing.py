import unittest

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


if __name__ == "__main__":
    unittest.main()
