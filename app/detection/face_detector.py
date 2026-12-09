from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class DetectedFace:
    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray  # shape (5, 2), source-image coordinates
    score: float


class FaceDetector:
    """OpenCV YuNet detector. No network access or implicit model download."""

    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.85,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
        min_face_size: int = 24,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"YuNet model not found: {self.model_path}. "
                "Copy the licensed ONNX model into models/detector/."
            )
        self.detector = cv2.FaceDetectorYN.create(
            str(self.model_path), "", (320, 320),
            score_threshold, nms_threshold, top_k
        )
        self.min_face_size = min_face_size

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a BGR color image with 3 channels.")

        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        if faces is None:
            return []

        results: list[DetectedFace] = []
        for row in faces:
            x, y, w, h = (float(v) for v in row[:4])
            if min(w, h) < self.min_face_size:
                continue
            x1 = max(0, int(np.floor(x)))
            y1 = max(0, int(np.floor(y)))
            x2 = min(width, int(np.ceil(x + w)))
            y2 = min(height, int(np.ceil(y + h)))
            landmarks = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
            results.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    landmarks=landmarks,
                    score=float(row[14]),
                )
            )
        return results
