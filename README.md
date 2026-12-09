# Retouch Studio

Offline-first desktop portrait retouching application for Windows x64.

## Development status

- [x] Stage 1: YuNet face detection, context crops, BiSeNet ONNX adapter and full-frame skin masks.
- [x] Stage 2 foundation: DoG defect candidates, component classification and Telea healing for small defects.
- [x] Stage 3 foundation: guided-filter smoothing with texture retention.
- [x] Stage 4 foundation: dark PySide6 UI, drag-and-drop, before/original toggle, sliders, mask overlays and save.
- [x] Stage 5 foundation: background batch processing with progress and output folder.
- [ ] Portrait quality validation and tuning (requires real model inference on representative photos).
- [x] LaMa ONNX adapter for large components (lazy CPU load, face-context crops).
- [ ] Stage 6: final Windows onedir build and clean-machine verification.

## Setup

Python 3.11 x64 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the model files explicitly and verify their SHA-256 checksums:

```powershell
download_models.bat
```

This is a developer setup action. The application never downloads models,
and the first application launch makes no network requests.

Run the application:

```powershell
python main.py
```

Run unit tests:

```powershell
python -m unittest discover -s tests -v
```

Build Windows x64 onedir distribution:

```powershell
build.bat
```

The build output is placed in `dist/RetouchStudio/`. All three SHA-256-verified
ONNX models and the third-party license notices are bundled from the local
`models/` and `licenses/` folders.

## Model licensing and provenance

- **YuNet:** OpenCV Zoo model directory is MIT licensed. The exact model is
  pinned by SHA-256 in `tools/download_models.py`. Include its upstream
  MIT notice when redistributing; it is bundled in `licenses/YUNET-MIT.txt`.
- **BiSeNet implementation:** MIT. Released ResNet18 v2 ONNX weights were
  trained on CelebAMask-HQ. The upstream project explicitly states that
  CelebAMask-HQ is for non-commercial research purposes only. This matches
  this personal/educational project; do not use the weights commercially.
  The exact ONNX release is pinned by SHA-256 in `tools/download_models.py`.
  The full code MIT notice is bundled in `licenses/BISENET-MIT.txt`.
- **OpenCV:** Apache-2.0.
- **ONNX Runtime:** MIT.
- **LaMa ONNX:** Apache-2.0 model/export from Carve, pinned to a Hugging Face
  revision and SHA-256 in `tools/download_models.py`. Loaded only when a face
  crop contains a large defect component. The model file is about 208 MB.
  The Apache-2.0 notice is bundled in `licenses/LAMA-APACHE-2.0.txt`.

Model references:
- https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- https://github.com/yakhyo/face-parsing
- https://github.com/yakhyo/face-parsing/releases/tag/weights
- https://github.com/switchablenorms/CelebAMask-HQ
- https://huggingface.co/Carve/LaMa-ONNX

## Controls

- **Sensitivity:** 2.0–4.5; higher values suppress more subtle candidates.
- **Smoothing strength:** 0–100%; limits smoothing to the semantic skin mask.
- **Pores / texture:** 0–100%; higher values restore more high-frequency detail.
- **Clean spots / smoothing:** can be enabled independently.
- **Show masks:** overlays the semantic skin mask or detected defect candidates.
- **Batch:** processes supported images in a selected folder and writes to
  `RetouchStudio_Output` without modifying originals.
- **Large defects:** LaMa runs only when a component exceeds the configured
  maximum area and only on the corresponding face context crop.

## Technical notes

The face parser uses the upstream BiSeNet ONNX preprocessing: RGB, 512x512,
float32, ImageNet mean/std normalization and 19 semantic classes. Skin uses
CelebAMask-HQ labels 1 (skin), 10 (nose) and 14 (neck); all other classes are
excluded. Semantic labels are not morphologically closed, so small eye, brow,
lip and glasses regions are not accidentally filled into the skin mask.

The current defect detector and smoothing implementation are algorithmic
foundations, not a claim of production-level retouch quality. No CPU timing
or visual-quality target is claimed until validation on representative
portraits has been completed.
