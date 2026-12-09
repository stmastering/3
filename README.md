# Retouch Studio

Offline-first desktop portrait retouching application for Windows x64.

## Development status

- [x] Stage 1 foundation: face detection, face crops, ONNX face parsing and full-frame skin masks.
- [ ] Stage 2: defect detection and healing.
- [ ] Stage 3: texture-preserving skin smoothing.
- [ ] Stage 4: desktop UI and before/after.
- [ ] Stage 5: batch processing.
- [ ] Stage 6: Windows packaging and clean-machine verification.

## Stage 1 setup

Python 3.11 x64 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the YuNet ONNX model at `models/detector/face_detection_yunet_2023mar.onnx`.
Place a compatible CelebAMask-HQ BiSeNet ONNX export at
`models/face_parser/bisenet_celebamask_hq.onnx`.

The application never downloads models. Missing or incompatible model files
produce an actionable error instead of silently substituting a network download.

## Model licensing

- YuNet implementation and model directory: MIT, as stated by OpenCV Zoo's
  `models/face_detection_yunet/LICENSE` and model README.
- BiSeNet face-parsing.PyTorch source code: MIT. This does **not** by itself
  establish a license for third-party pretrained weights or an ONNX conversion.
  Do not redistribute parser weights until the exact weight source and its
  terms are verified. The parser adapter is included, but no unverified weights
  are bundled.
- LaMa is not part of Stage 1. Its exact weight artifact and license will be
  checked before it is added.

Upstream references:
- https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- https://github.com/zllrunning/face-parsing.PyTorch

## Stage 1 API

`FaceDetector.detect(image)` returns face boxes and five landmarks.
`FaceCrop.from_bbox(...)` creates a context crop with configurable margin.
`FaceParser.parse(crop)` returns a CelebAMask-HQ label map.
`build_skin_mask(...)` maps skin, nose and neck labels into a feathered
full-frame mask while excluding eyes, brows, lips, hair, glasses and accessories.

The current default skin classes are 1 (skin), 10 (nose), and 14 (neck),
matching the CelebAMask-HQ class mapping specified for this project.

## Run the Stage 1 smoke test

```powershell
python -m tests.test_stage1 path\to\portrait.jpg
```

This requires both model files to have been supplied locally.
