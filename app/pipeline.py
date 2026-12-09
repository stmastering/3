from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import DetectionConfig, ModelPaths, ParsingConfig
from app.detection.face_crop import FaceCrop
from app.detection.face_detector import DetectedFace, FaceDetector
from app.parsing.face_parser import FaceParser
from app.parsing.skin_mask import build_skin_mask
from app.retouch.defect_detector import DefectDetector, DefectResult
from app.retouch.heal import heal_small_defects
from app.retouch.lama import LamaInpainter
from app.retouch.smoothing import smooth_skin


@dataclass(slots=True)
class FaceAnalysis:
    face: DetectedFace
    crop: FaceCrop
    skin_mask: np.ndarray


@dataclass(slots=True)
class RetouchResult:
    image: np.ndarray
    skin_mask: np.ndarray
    defect_mask: np.ndarray
    large_defect_mask: np.ndarray
    faces: list[FaceAnalysis]


class RetouchPipeline:
    """Offline CPU portrait pipeline. Model files must already exist locally."""

    def __init__(
        self,
        model_paths: ModelPaths | None = None,
        detection: DetectionConfig | None = None,
        parsing: ParsingConfig | None = None,
    ) -> None:
        paths = model_paths or ModelPaths()
        det_cfg = detection or DetectionConfig()
        parse_cfg = parsing or ParsingConfig()
        self.detector = FaceDetector(
            paths.detector, det_cfg.score_threshold, det_cfg.nms_threshold,
            det_cfg.top_k, det_cfg.min_face_size
        )
        self.parser = FaceParser(paths.parser, parse_cfg.input_size)
        self.crop_margin = det_cfg.crop_margin
        self.skin_classes = parse_cfg.skin_classes
        self.feather_sigma = parse_cfg.feather_sigma
        self.defect_detector = DefectDetector()
        self.lama_model_path = paths.lama
        self._lama: LamaInpainter | None = None

    def analyze(self, bgr_image: np.ndarray) -> list[FaceAnalysis]:
        detected = self.detector.detect(bgr_image)
        analyses: list[FaceAnalysis] = []
        for face in detected:
            crop = FaceCrop.from_bbox(bgr_image, face.bbox, self.crop_margin)
            mask = build_skin_mask(
                bgr_image.shape, crop, self.parser,
                self.skin_classes, self.feather_sigma
            )
            analyses.append(FaceAnalysis(face, crop, mask))
        return analyses

    def process(
        self,
        bgr_image: np.ndarray,
        sensitivity: float = 3.0,
        smoothing_enabled: bool = True,
        healing_enabled: bool = True,
        smoothing_strength: float = 0.6,
        texture_keep: float = 0.45,
    ) -> RetouchResult:
        faces = self.analyze(bgr_image)
        full_skin = np.zeros(bgr_image.shape[:2], dtype=np.uint8)
        for face in faces:
            full_skin = np.maximum(full_skin, face.skin_mask)

        output = bgr_image.copy()
        defect_mask = np.zeros(bgr_image.shape[:2], dtype=np.uint8)
        small_mask = np.zeros_like(defect_mask)
        large_mask = np.zeros_like(defect_mask)
        components: list[tuple[int, int, int, int, int]] = []
        # Analyze each face crop independently. This keeps robust thresholds
        # local to each face and scales connected-component areas with crop size.
        for face in faces:
            left, top, right, bottom = face.crop.bounds
            crop_image = output[top:bottom, left:right]
            crop_skin = face.skin_mask[top:bottom, left:right]
            crop_scale = float(np.sqrt(crop_image.shape[0] * crop_image.shape[1]) / 512.0)
            crop_defects = self.defect_detector.detect(
                crop_image, crop_skin, sensitivity, area_scale=crop_scale
            )
            defect_mask[top:bottom, left:right] = np.maximum(
                defect_mask[top:bottom, left:right], crop_defects.mask
            )
            small_mask[top:bottom, left:right] = np.maximum(
                small_mask[top:bottom, left:right], crop_defects.small_mask
            )
            large_mask[top:bottom, left:right] = np.maximum(
                large_mask[top:bottom, left:right], crop_defects.large_mask
            )
            components.extend(
                (x + left, y + top, w, h, area)
                for x, y, w, h, area in crop_defects.components
            )
        defects = DefectResult(defect_mask, small_mask, large_mask, components)
        if healing_enabled and np.any(defects.small_mask):
            output = heal_small_defects(output, defects.small_mask)
        if healing_enabled and np.any(defects.large_mask):
            if self._lama is None:
                self._lama = LamaInpainter(self.lama_model_path)
            # Run LaMa only on face context crops that contain large components.
            for face in faces:
                left, top, right, bottom = face.crop.bounds
                crop_mask = defects.large_mask[top:bottom, left:right]
                if not np.any(crop_mask):
                    continue
                output_crop = output[top:bottom, left:right]
                output[top:bottom, left:right] = self._lama.inpaint(
                    output_crop, crop_mask
                )
        if smoothing_enabled and np.any(full_skin):
            output = smooth_skin(
                output, full_skin, strength=smoothing_strength,
                texture_keep=texture_keep
            )
        return RetouchResult(
            image=output,
            skin_mask=full_skin,
            defect_mask=defects.mask,
            large_defect_mask=defects.large_mask,
            faces=faces,
        )


# Backward-compatible name used by the Stage 1 smoke test.
Stage1Pipeline = RetouchPipeline
