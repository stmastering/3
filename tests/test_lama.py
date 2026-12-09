import unittest

import numpy as np

from app.retouch.lama import LamaInpainter


class FakeSession:
    def run(self, output_names, inputs):
        self.inputs = inputs
        # Simulate a model filling the whole crop with a constant RGB value.
        return [np.full((1, 3, 512, 512), 180.0, dtype=np.float32)]


class LamaAdapterTests(unittest.TestCase):
    def test_prepare_uses_expected_tensor_shapes_and_binary_mask(self):
        image = np.zeros((120, 80, 3), dtype=np.uint8)
        mask = np.zeros((120, 80), dtype=np.uint8)
        mask[30:70, 20:60] = 255
        image_tensor, mask_tensor, content, original_size = LamaInpainter._prepare(
            image, mask
        )
        self.assertEqual(image_tensor.shape, (1, 3, 512, 512))
        self.assertEqual(mask_tensor.shape, (1, 1, 512, 512))
        self.assertEqual(original_size, (80, 120))
        self.assertEqual(set(np.unique(mask_tensor)), {0.0, 1.0})
        self.assertGreater(content[2], 0)
        self.assertGreater(content[3], 0)

    def test_inpaint_preserves_pixels_outside_defect_mask(self):
        image = np.full((80, 100, 3), 90, dtype=np.uint8)
        mask = np.zeros((80, 100), dtype=np.uint8)
        mask[30:50, 40:60] = 255
        inpainter = LamaInpainter.__new__(LamaInpainter)
        inpainter.session = FakeSession()
        inpainter.output_name = "output"
        result = inpainter.inpaint(image, mask, feather_sigma=0.0, dilation_size=1)
        self.assertEqual(result.shape, image.shape)
        self.assertTrue(np.array_equal(result[mask == 0], image[mask == 0]))
        self.assertTrue(np.any(result[mask > 0] != image[mask > 0]))


if __name__ == "__main__":
    unittest.main()
