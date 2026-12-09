from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    (
        "models/detector/scrfd_500m.onnx",
        "https://huggingface.co/tonythethompson/insightface-buffalo-s-onnx/resolve/330345a/scrfd_500m.onnx",
        "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a",
    ),
    (
        "models/face_parser/resnet18_v2.onnx",
        "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx",
        "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16",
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
            request = urllib.request.Request(url, headers={"User-Agent": "RetouchStudio-model-setup"})
            with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            actual = sha256(temporary)
            if actual != expected:
                raise RuntimeError(f"SHA-256 mismatch for {relative}: expected {expected}, got {actual}")
            temporary.replace(destination)
            print(f"Verified: {relative}")
        finally:
            if temporary.exists():
                temporary.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
