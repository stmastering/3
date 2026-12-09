from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    input_size: tuple[int, int] = (640, 640)
    score_threshold: float = 0.50
    nms_threshold: float = 0.40
    crop_margin: float = 0.50
    min_face_size: int = 24
    intra_op_threads: int = 0


@dataclass(frozen=True, slots=True)
class ParsingConfig:
    input_size: tuple[int, int] = (512, 512)
    feather_sigma: float = 5.0
    skin_classes: tuple[int, ...] = (1, 10, 14)
    excluded_classes: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 18)


@dataclass(frozen=True, slots=True)
class ModelPaths:
    detector: Path = MODELS_DIR / "detector" / "scrfd_500m.onnx"
    parser: Path = MODELS_DIR / "face_parser" / "resnet18_v2.onnx"
    lama: Path = MODELS_DIR / "lama" / "lama_fp32.onnx"
