from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    (
        "models/detector/face_detection_yunet_2023mar.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    (
        "models/face_parser/resnet18_v2.onnx",
        "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx",
        "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16",
    ),
    (
        "models/lama/lama_fp32.onnx",
        "https://huggingface.co/Carve/LaMa-ONNX/resolve/a3ee2fca54baebec351b8fa7786154ffa7555aa6/lama_fp32.onnx",
        "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
    ),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    for relative, url, expected in MODELS:
        destination = ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and sha256(destination) == expected:
            print(f"Verified existing model: {relative}")
            continue

        temporary = destination.with_suffix(destination.suffix + ".download")
        print(f"Downloading {relative}")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "RetouchStudio-model-setup"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                with temporary.open("wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
            actual = sha256(temporary)
            if actual != expected:
                raise RuntimeError(
                    f"SHA-256 mismatch for {relative}: expected {expected}, got {actual}"
                )
            temporary.replace(destination)
            print(f"Verified: {relative}")
        finally:
            if temporary.exists():
                temporary.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
