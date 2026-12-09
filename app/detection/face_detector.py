from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class DetectedFace:
    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray
    score: float


def _opencv_compatible_path(path: Path) -> str:
    """OpenCV's Windows ONNX importer may fail on Unicode paths."""
    resolved = str(path.resolve())
    if os.name != "nt" or resolved.isascii():
        return resolved

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_short_path = kernel32.GetShortPathNameW
    get_short_path.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
    get_short_path.restype = ctypes.c_uint
    required = get_short_path(resolved, None, 0)
    if required:
        buffer = ctypes.create_unicode_buffer(required)
        written = get_short_path(resolved, buffer, required)
        short_path = buffer.value if written else ""
        if short_path and short_path.isascii():
            return short_path

    # Last resort: stage the model in an ASCII-named directory at the drive root.
    # This avoids OpenCV's narrow-path handling even when the user profile is Unicode.
    drive = Path(resolved).drive or "C:"
    staging = Path(drive + "\\\\RetouchStudioModels")
    try:
        staging.mkdir(parents=True, exist_ok=True)
        staged = staging / path.name
        if not staged.is_file() or staged.stat().st_size != path.stat().st_size:
            staged.write_bytes(path.read_bytes())
        return str(staged)
    except OSError as exc:
        raise OSError(
            "OpenCV cannot read the model from a Unicode Windows path, and "
            "the model could not be copied to an ASCII path. Move the app to "
            "a folder with an English-only path or grant write access to the drive root."
        ) from exc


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
        opencv_path = _opencv_compatible_path(self.model_path)
        self.detector = cv2.FaceDetectorYN.create(
            opencv_path, "", (320, 320),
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
