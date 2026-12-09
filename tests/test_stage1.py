from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from app.pipeline import Stage1Pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Retouch Studio Stage 1 smoke test")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")

    pipeline = Stage1Pipeline()
    analyses = pipeline.analyze(image)
    print(f"Detected faces: {len(analyses)}")
    for index, analysis in enumerate(analyses, start=1):
        print(
            f"Face {index}: bbox={analysis.face.bbox}, "
            f"confidence={analysis.face.score:.3f}, "
            f"skin_pixels={(analysis.skin_mask > 0).sum()}"
        )
        cv2.imwrite(f"stage1_face_{index}_skin_mask.png", analysis.skin_mask)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
