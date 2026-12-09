from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from app.config import DetectionConfig, ModelPaths, ParsingConfig
from app.detection.face_crop import FaceCrop
from app.detection.face_detector import DetectedFace, SCRFDDetector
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
    """Offline CPU portrait pipeline. Models are local ONNX files only."""

    def __init__(self, model_paths: ModelPaths | None = None,
                 detection: DetectionConfig | None = None,
                 parsing: ParsingConfig | None = None) -> None:
        paths = model_paths or ModelPaths()
        det = detection or DetectionConfig()
        parse = parsing or ParsingConfig()
        self.detector = SCRFDDetector(
            paths.detector, det.input_size, det.score_threshold,
            det.nms_threshold, det.min_face_size, det.intra_op_threads,
        )
        self.parser = FaceParser(paths.parser, parse.input_size, det.intra_op_threads)
        self.crop_margin = det.crop_margin
        self.skin_classes = parse.skin_classes
        self.feather_sigma = parse.feather_sigma
        self.defect_detector = DefectDetector()
        self.lama_model_path = paths.lama
        self._lama: LamaInpainter | None = None

    def analyze(self, bgr_image: np.ndarray) -> list[FaceAnalysis]:
        analyses = []
        for face in self.detector.detect(bgr_image):
            crop = FaceCrop.from_bbox(bgr_image, face.bbox, self.crop_margin)
            mask = build_skin_mask(bgr_image.shape, crop, self.parser,
                                   self.skin_classes, self.feather_sigma)
            analyses.append(FaceAnalysis(face, crop, mask))
        return analyses

    def process(self, bgr_image: np.ndarray, sensitivity: float = 3.0,
                smoothing_enabled: bool = True, healing_enabled: bool = True,
                smoothing_strength: float = 0.6, texture_keep: float = 0.45) -> RetouchResult:
        faces = self.analyze(bgr_image)
        full_skin = np.zeros(bgr_image.shape[:2], dtype=np.uint8)
        for face in faces:
            full_skin = np.maximum(full_skin, face.skin_mask)
        output = bgr_image.copy()
        defect_mask = np.zeros(bgr_image.shape[:2], dtype=np.uint8)
        small_mask = np.zeros_like(defect_mask)
        large_mask = np.zeros_like(defect_mask)
        components = []
        for face in faces:
            left, top, right, bottom = face.crop.bounds
            crop_image = output[top:bottom, left:right]
            crop_skin = face.skin_mask[top:bottom, left:right]
            scale = float(np.sqrt(crop_image.shape[0] * crop_image.shape[1]) / 512.0)
            found = self.defect_detector.detect(crop_image, crop_skin, sensitivity, area_scale=scale)
            defect_mask[top:bottom, left:right] = np.maximum(defect_mask[top:bottom, left:right], found.mask)
            small_mask[top:bottom, left:right] = np.maximum(small_mask[top:bottom, left:right], found.small_mask)
            large_mask[top:bottom, left:right] = np.maximum(large_mask[top:bottom, left:right], found.large_mask)
            components.extend((x + left, y + top, w, h, area) for x, y, w, h, area in found.components)
        defects = DefectResult(defect_mask, small_mask, large_mask, components)
        if healing_enabled and np.any(defects.small_mask):
            output = heal_small_defects(output, defects.small_mask)
        if healing_enabled and np.any(defects.large_mask):
            if self._lama is None:
                self._lama = LamaInpainter(self.lama_model_path)
            for face in faces:
                left, top, right, bottom = face.crop.bounds
                mask = defects.large_mask[top:bottom, left:right]
                if np.any(mask):
                    output[top:bottom, left:right] = self._lama.inpaint(output[top:bottom, left:right], mask)
        if smoothing_enabled and np.any(full_skin):
            output = smooth_skin(output, full_skin, strength=smoothing_strength, texture_keep=texture_keep)
        return RetouchResult(output, full_skin, defects.mask, defects.large_mask, faces)


Stage1Pipeline = RetouchPipeline
