# Retouch Studio

Offline Windows x64 portrait retouching application. All runtime inference uses ONNX Runtime CPU; PyTorch is not a runtime or build dependency.

## Current development stage

- [x] SCRFD-500M ONNX detector adapter (custom output decoding, anchors, NMS)
- [x] BiSeNet ResNet18 ONNX parser adapter and full-frame skin-mask mapping
- [ ] Stage 1 validation on portrait set and profile/multi-face cases
- [ ] DoG defect detection, Telea healing, MI-GAN base inpainting and optional LaMa HQ pack
- [ ] Texture-preserving smoothing
- [ ] UI, before/after, masks and batch mode
- [ ] Windows portable build and clean-machine test

Stage 1 is implemented in code but not marked production-validated until real model inference and mask visual inspection are completed.

## Stage 1 files

- `app/detection/face_detector.py`: SCRFD ONNX session, resize/pad, multi-stride anchor decoding and NMS.
- `app/detection/face_crop.py`: face context crop with configurable 50% margin.
- `app/parsing/face_parser.py`: BiSeNet ONNX inference.
- `app/parsing/skin_mask.py`: class IDs 1/10/14 and full-frame soft mask placement.
- `app/pipeline.py`: connects all faces to parser and existing processing stages.

## Models and licensing

See [models/README.md](models/README.md) and [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md).

- SCRFD-500M: 2.52 MB, SHA256 pinned. Official InsightFace pretrained-model terms are non-commercial research only.
- BiSeNet ResNet18 v2: upstream reports approximately 53 MB ONNX. MIT code; weights trained on CelebAMask-HQ, non-commercial research terms.
- Personal/non-commercial use only. A mirror's repository license label does not override upstream pretrained-weight or dataset restrictions.

## Setup

Python 3.11 x64:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python tools/download_models.py
python tools/verify_models.py
python main.py
```

Tests: `python -m unittest discover -s tests -v`.
Build: `build.bat`.

No model downloads occur at application runtime. The Windows package includes model files. LaMa is no longer part of the base Stage 1 package; the later inpainting stage will separate optional HQ weights as requested.
