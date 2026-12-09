from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class LamaInpainter:
    """Lazy CPU ONNX adapter for the fixed 512x512 LaMa FP32 export."""

    SIZE = 512

    def __init__(self, model_path: str | Path, intra_op_threads: int = 0) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"LaMa model not found: {self.model_path}. "
                "Run the developer model setup before using large-defect repair."
            )
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads > 0:
            options.intra_op_num_threads = intra_op_threads
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = {item.name: item for item in self.session.get_inputs()}
        if "image" not in inputs or "mask" not in inputs:
            raise RuntimeError(
                "Unsupported LaMa ONNX signature: expected inputs 'image' and 'mask'."
            )
        self.output_name = self.session.get_outputs()[0].name

    @classmethod
    def _prepare(cls, bgr_crop: np.ndarray, mask: np.ndarray):
        if bgr_crop is None or bgr_crop.size == 0:
            raise ValueError("LaMa crop is empty.")
        if mask.shape != bgr_crop.shape[:2]:
            raise ValueError("LaMa mask dimensions must match its image crop.")

        height, width = mask.shape
        scale = min(cls.SIZE / width, cls.SIZE / height)
        resized_w = max(1, min(cls.SIZE, int(round(width * scale))))
        resized_h = max(1, min(cls.SIZE, int(round(height * scale))))
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        rgb = cv2.resize(rgb, (resized_w, resized_h), interpolation=interpolation)
        binary = cv2.resize(
            (mask > 0).astype(np.uint8),
            (resized_w, resized_h),
            interpolation=cv2.INTER_NEAREST,
        )

        pad_x = cls.SIZE - resized_w
        pad_y = cls.SIZE - resized_h
        left, top = pad_x // 2, pad_y // 2
        right, bottom = pad_x - left, pad_y - top
        rgb = cv2.copyMakeBorder(
            rgb, top, bottom, left, right, cv2.BORDER_REFLECT_101
        )
        binary = cv2.copyMakeBorder(
            binary, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
        )
        image_tensor = np.transpose(
            rgb.astype(np.float32) / 255.0, (2, 0, 1)
        )[None, ...]
        mask_tensor = binary.astype(np.float32)[None, None, ...]
        return image_tensor, mask_tensor, (left, top, resized_w, resized_h), (width, height)

    def inpaint(
        self,
        bgr_crop: np.ndarray,
        defect_mask: np.ndarray,
        feather_sigma: float = 2.0,
        dilation_size: int = 3,
    ) -> np.ndarray:
        if feather_sigma < 0:
            raise ValueError("Feather sigma cannot be negative.")
        image_tensor, mask_tensor, content, original_size = self._prepare(
            bgr_crop, defect_mask
        )
        if not np.any(mask_tensor):
            return bgr_crop.copy()

        output = self.session.run(
            [self.output_name],
            {"image": image_tensor, "mask": mask_tensor},
        )[0]
        if output.ndim != 4 or output.shape[1] != 3:
            raise RuntimeError(f"Unexpected LaMa output shape: {output.shape}")

        left, top, resized_w, resized_h = content
        rgb_fill = np.clip(output[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
        rgb_fill = rgb_fill[top:top + resized_h, left:left + resized_w]
        width, height = original_size
        interpolation = cv2.INTER_CUBIC if resized_w < width or resized_h < height else cv2.INTER_AREA
        rgb_fill = cv2.resize(rgb_fill, (width, height), interpolation=interpolation)
        bgr_fill = cv2.cvtColor(rgb_fill, cv2.COLOR_RGB2BGR)

        size = max(1, int(dilation_size))
        if size % 2 == 0:
            size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        blend_mask = cv2.dilate(
            (defect_mask > 0).astype(np.uint8) * 255, kernel, iterations=1
        )
        if feather_sigma > 0:
            ksize = max(3, int(round(feather_sigma * 6)) | 1)
            alpha = cv2.GaussianBlur(blend_mask, (ksize, ksize), feather_sigma)
        else:
            alpha = blend_mask
        alpha = (alpha.astype(np.float32) / 255.0)[..., None]
        result = (
            bgr_crop.astype(np.float32) * (1.0 - alpha)
            + bgr_fill.astype(np.float32) * alpha
        )
        return np.clip(result, 0, 255).astype(np.uint8)
