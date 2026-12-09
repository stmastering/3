import unittest
import numpy as np

from app.detection.face_detector import SCRFDDetector


class SCRFDDecodeTests(unittest.TestCase):
    def test_decodes_three_stride_outputs(self):
        detector = SCRFDDetector.__new__(SCRFDDetector)
        detector.input_size = (64, 64)
        detector.score_threshold = 0.5
        detector.nms_threshold = 0.4
        detector.min_face_size = 1
        outputs = []
        for n in (128, 32, 8):
            scores = np.zeros((1, n, 1), dtype=np.float32)
            boxes = np.ones((1, n, 4), dtype=np.float32)
            outputs.extend([scores, boxes])
        outputs[0][0, 0, 0] = 0.99
        faces = detector._decode(outputs, 1.0, (64, 64))
        self.assertEqual(len(faces), 1)
        self.assertGreater(faces[0].score, 0.9)
        self.assertEqual(faces[0].landmarks.shape, (5, 2))

    def test_no_confident_detections(self):
        detector = SCRFDDetector.__new__(SCRFDDetector)
        detector.input_size = (64, 64)
        detector.score_threshold = 0.5
        detector.nms_threshold = 0.4
        detector.min_face_size = 1
        outputs = []
        for n in (128, 32, 8):
            outputs.extend([np.zeros((1, n, 1), np.float32), np.ones((1, n, 4), np.float32)])
        self.assertEqual(detector._decode(outputs, 1.0, (64, 64)), [])


if __name__ == "__main__":
    unittest.main()
