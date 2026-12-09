from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True, slots=True)
class DetectedFace:
    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray
    score: float


def _ort_path(path: Path) -> str:
    """Return an ASCII Windows short path where possible (ORT also uses wide paths)."""
    resolved = str(path.resolve())
    if os.name != "nt" or resolved.isascii():
        return resolved
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    fn = kernel32.GetShortPathNameW
    fn.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
    fn.restype = ctypes.c_uint
    size = fn(resolved, None, 0)
    if size:
        buf = ctypes.create_unicode_buffer(size)
        if fn(resolved, buf, size) and buf.value.isascii():
            return buf.value
    return resolved


class SCRFDDetector:
    """Small SCRFD-500M ONNX detector with local anchor decoding and NMS."""

    def __init__(
        self, model_path: str | Path, input_size: tuple[int, int] = (640, 640),
        score_threshold: float = 0.50, nms_threshold: float = 0.40,
        min_face_size: int = 24, intra_op_threads: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"SCRFD ONNX model not found: {self.model_path}")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads
        self.session = ort.InferenceSession(
            _ort_path(self.model_path), sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input = self.session.get_inputs()[0]
        self.input_name = self.input.name
        shape = self.input.shape
        if len(shape) != 4 or shape[1] not in (3, "3"):
            raise ValueError(f"Unsupported SCRFD input shape: {shape}")
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.min_face_size = min_face_size
        self.output_names = [x.name for x in self.session.get_outputs()]

    @staticmethod
    def _flat(output: np.ndarray, width: int) -> np.ndarray:
        value = np.asarray(output)
        value = np.squeeze(value)
        if value.ndim == 1:
            value = value.reshape(-1, width)
        elif value.ndim == 2 and value.shape[-1] != width and value.shape[0] == width:
            value = value.T
        if value.ndim != 2 or value.shape[-1] != width:
            raise ValueError(f"Unexpected SCRFD output tensor shape {np.asarray(output).shape}")
        return value.astype(np.float32, copy=False)

    def _decode(self, outputs: list[np.ndarray], scale: float,
                original_size: tuple[int, int]) -> list[DetectedFace]:
        grouped: dict[int, dict[int, np.ndarray]] = {1: {}, 4: {}, 10: {}}
        for output in outputs:
            arr = np.asarray(output)
            squeezed = np.squeeze(arr)
            if squeezed.ndim == 1:
                width = 1
            elif squeezed.ndim == 2:
                width = 1 if squeezed.shape[-1] == 1 or squeezed.shape[0] == 1 else squeezed.shape[-1]
            else:
                continue
            if width not in grouped:
                continue
            flat = self._flat(arr, width)
            n = flat.shape[0]
            stride = next((s for s in (8, 16, 32) if n == (self.input_size[0] // s) * (self.input_size[1] // s) * 2), None)
            if stride is not None:
                grouped[width][stride] = flat

        boxes, scores, points = [], [], []
        ih, iw = self.input_size[1], self.input_size[0]
        for stride in (8, 16, 32):
            score_arr = grouped[1].get(stride)
            box_arr = grouped[4].get(stride)
            if score_arr is None or box_arr is None:
                continue
            gh, gw = ih // stride, iw // stride
            centers = np.stack(np.meshgrid(np.arange(gw), np.arange(gh)), axis=-1).astype(np.float32)
            centers = (centers.reshape(-1, 2) * stride).repeat(2, axis=0)
            score = score_arr.reshape(-1)
            dist = box_arr.reshape(-1, 4) * stride
            xy1 = centers - dist[:, :2]
            xy2 = centers + dist[:, 2:]
            boxes.append(np.concatenate((xy1, xy2), axis=1))
            scores.append(score)
            kp = grouped[10].get(stride)
            if kp is not None:
                points.append((centers[:, None, :] + kp.reshape(-1, 5, 2) * stride))
            else:
                points.append(np.zeros((len(score), 5, 2), dtype=np.float32))

        if not boxes:
            raise RuntimeError("SCRFD outputs did not match expected stride/anchor layout.")
        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        points = np.concatenate(points) / scale
        h, w = original_size
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
        valid = np.where(scores >= self.score_threshold)[0]
        if not len(valid):
            return []
        xywh = boxes[valid].copy()
        xywh[:, 2:] -= xywh[:, :2]
        keep_local = cv2.dnn.NMSBoxes(
            xywh.tolist(), scores[valid].tolist(),
            self.score_threshold, self.nms_threshold
        )
        if len(keep_local) == 0:
            return []
        keep = valid[np.asarray(keep_local).reshape(-1)]
        results = []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            if min(x2 - x1, y2 - y1) < self.min_face_size:
                continue
            results.append(DetectedFace(
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                landmarks=points[i].astype(np.float32),
                score=float(scores[i]),
            ))
        return results

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a non-empty BGR image with 3 channels.")
        h, w = image.shape[:2]
        target_w, target_h = self.input_size
        scale = min(target_w / w, target_h / h)
        resized = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))))
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        rh, rw = resized.shape[:2]
        canvas[:rh, :rw] = resized
        tensor = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, self.input_size,
            (127.5, 127.5, 127.5), swapRB=True,
        )
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        return self._decode(outputs, scale, (h, w))


# Compatibility alias for existing pipeline/UI imports.
FaceDetector = SCRFDDetector
