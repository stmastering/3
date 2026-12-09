from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import DetectionConfig, ModelPaths, ParsingConfig
from app.detection.face_crop import FaceCrop
from app.detection.face_detector import DetectedFace, FaceDetector
from app.parsing.face_parser import FaceParser
from app.parsing.skin_mask import build_skin_mask


@dataclass(slots=True)
class FaceAnalysis:
    face: DetectedFace
    crop: FaceCrop
    skin_mask: np.ndarray


class Stage1Pipeline:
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

    def analyze(self, bgr_image: np.ndarray) -> list[FaceAnalysis]:
        faces = self.detector.detect(bgr_image)
        analyses: list[FaceAnalysis] = []
        for face in faces:
            crop = FaceCrop.from_bbox(bgr_image, face.bbox, self.crop_margin)
            mask = build_skin_mask(
                bgr_image.shape, crop, self.parser,
                self.skin_classes, self.feather_sigma
            )
            analyses.append(FaceAnalysis(face, crop, mask))
        return analyses
