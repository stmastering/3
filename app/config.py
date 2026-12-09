from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    score_threshold: float = 0.85
    nms_threshold: float = 0.30
    top_k: int = 5000
    crop_margin: float = 0.50
    min_face_size: int = 24


@dataclass(frozen=True, slots=True)
class ParsingConfig:
    input_size: tuple[int, int] = (512, 512)
    feather_sigma: float = 5.0
    skin_classes: tuple[int, ...] = (1, 10, 14)
    # BiSeNet/CelebAMask-HQ label ids for facial parts to exclude.
    excluded_classes: tuple[int, ...] = (
        2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 18
    )


@dataclass(frozen=True, slots=True)
class ModelPaths:
    detector: Path = MODELS_DIR / "detector" / "face_detection_yunet_2023mar.onnx"
    parser: Path = MODELS_DIR / "face_parser" / "resnet18_v2.onnx"
    lama: Path = MODELS_DIR / "lama" / "lama_fp32.onnx"
