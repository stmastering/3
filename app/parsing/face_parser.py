from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class FaceParser:
    """ONNX adapter for a BiSeNet CelebAMask-HQ semantic segmentation export.

    Preprocessing follows face-parsing.PyTorch/test.py:
    RGB float32 NCHW with ImageNet mean/std normalization.
    Expected output: logits/probabilities NCHW or NHW with 19 classes.
    """

    _MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)[None, :, None, None]
    _STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)[None, :, None, None]

    def __init__(
        self,
        model_path: str | Path,
        input_size: tuple[int, int] = (512, 512),
        intra_op_threads: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Face parsing model not found: {self.model_path}. "
                "No model is downloaded automatically."
            )
        options = ort.SessionOptions()
        if intra_op_threads > 0:
            options.intra_op_num_threads = intra_op_threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_size = input_size

    def parse(self, bgr_crop: np.ndarray) -> np.ndarray:
        if bgr_crop is None or bgr_crop.size == 0:
            raise ValueError("Face crop is empty.")
        width, height = self.input_size
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        tensor = resized.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        tensor = (tensor - self._MEAN) / self._STD

        output = np.asarray(
            self.session.run([self.output_name], {self.input_name: tensor})[0]
        )
        if output.ndim == 4:
            if output.shape[1] == 19:
                labels = np.argmax(output[0], axis=0)
            elif output.shape[-1] == 19:
                labels = np.argmax(output[0], axis=-1)
            else:
                raise ValueError(
                    f"Parser output must have 19 classes; got shape {output.shape}."
                )
        elif output.ndim == 3:
            labels = output[0] if output.shape[0] == 1 else np.argmax(output, axis=0)
        else:
            raise ValueError(f"Unsupported parser output shape: {output.shape}")

        labels = labels.astype(np.uint8)
        return cv2.resize(
            labels, (bgr_crop.shape[1], bgr_crop.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )
