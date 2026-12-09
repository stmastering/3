# Retouch Studio

Offline-first desktop portrait retouching application for Windows x64.

## Development status

- [x] Stage 1 foundation: YuNet face detection, context crops, BiSeNet ONNX adapter and full-frame skin masks.
- [x] Stage 2 foundation: DoG defect candidates, connected-component classification and OpenCV Telea healing for small defects.
- [ ] Stage 2 validation: portrait dataset, false-positive tuning and LaMa integration for large defects.
- [ ] Stage 3: texture-preserving skin smoothing.
- [ ] Stage 4: desktop UI and before/after.
- [ ] Stage 5: batch processing.
- [ ] Stage 6: Windows packaging and clean-machine verification.

## Stage 1/2 setup

Python 3.11 x64 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the YuNet ONNX model at `models/detector/face_detection_yunet_2023mar.onnx`.
Place the BiSeNet model at `models/face_parser/resnet18_v2.onnx`.

The parser adapter follows the upstream preprocessing exactly: RGB, 512x512,
float32, ImageNet mean/std normalization. It uses the 19-class output map.
The v2 weights are preferred because the upstream project fixed left/right
label assignment in those weights.

The application never downloads models. Missing or incompatible model files
produce an actionable error instead of silently substituting a network download.

## Model licensing and provenance

- **YuNet:** OpenCV Zoo model directory is MIT licensed. Keep the upstream
  license with redistributed model files.
- **BiSeNet implementation:** MIT. The released weights were trained on
  CelebAMask-HQ, which the upstream project describes as non-commercial
  research only. This fits this personal, educational, non-commercial project.
  Do not use these weights commercially. Keep upstream attribution and terms.
- **LaMa:** not bundled yet. Before integration, pin the exact checkpoint,
  source URL, checksum and redistribution/use terms.
- **OpenCV:** Apache-2.0; **ONNX Runtime:** MIT.

Upstream references:
- https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- https://github.com/yakhyo/face-parsing
- https://github.com/yakhyo/face-parsing/releases/tag/weights
- https://github.com/switchablenorms/CelebAMask-HQ

## Stage 1 API

`FaceDetector.detect(image)` returns face boxes and five landmarks.
`FaceCrop.from_bbox(...)` creates a context crop with configurable margin.
`FaceParser.parse(crop)` returns a CelebAMask-HQ label map.
`build_skin_mask(...)` maps skin, nose and neck labels into a feathered
full-frame mask while excluding all other semantic classes.

## Stage 2 API

`DefectDetector.detect(image, skin_mask, sensitivity)` returns a defect mask,
small-defect mask and large-defect mask. Small components are healed with
OpenCV Telea; large components are retained for the later LaMa path.

## Tests

```powershell
python -m unittest discover -s tests -v
python -m tests.test_stage1 path\to\portrait.jpg
```

The smoke test requires both model files locally. No end-to-end accuracy or
performance claim is made until real portrait validation has been run.
