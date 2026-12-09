from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import ModelPaths
from app.detection.face_detector import SCRFDDetector
from app.parsing.face_parser import FaceParser


def main() -> int:
    paths = ModelPaths()
    detector = SCRFDDetector(paths.detector)
    parser = FaceParser(paths.parser)
    print(f"SCRFD loaded: {paths.detector}")
    print(f"SCRFD input: {detector.input.shape}; outputs: {[x.shape for x in detector.session.get_outputs()]}")
    print(f"BiSeNet loaded: {paths.parser}")
    print(f"Parser input: {parser.session.get_inputs()[0].shape}")
    print(f"Parser output: {parser.session.get_outputs()[0].shape}")
    del detector, parser
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
