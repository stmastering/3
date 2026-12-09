from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution as `python tools/verify_models.py` from repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import ModelPaths
from app.detection.face_detector import FaceDetector
from app.parsing.face_parser import FaceParser
from app.retouch.lama import LamaInpainter


def main() -> int:
    paths = ModelPaths()
    detector = FaceDetector(paths.detector)
    parser = FaceParser(paths.parser)
    lama = LamaInpainter(paths.lama)
    print(f"YuNet loaded: {paths.detector}")
    print(f"BiSeNet loaded: {paths.parser}")
    print(f"Parser input: {parser.session.get_inputs()[0].shape}")
    print(f"Parser output: {parser.session.get_outputs()[0].shape}")
    print(f"LaMa loaded: {paths.lama}")
    print(f"LaMa inputs: {[item.name + str(item.shape) for item in lama.session.get_inputs()]}")
    del detector, parser, lama
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
