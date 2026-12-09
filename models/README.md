# Local model files

The application performs no downloads at runtime. Model downloads are a developer/build step.

## SCRFD-500M face detector

- File: `detector/scrfd_500m.onnx`
- Source: https://huggingface.co/tonythethompson/insightface-buffalo-s-onnx
- Pinned revision: `330345a`
- Size: 2.52 MB
- SHA-256: `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`
- The SCRFD ONNX is from the InsightFace buffalo_s model package. InsightFace code is MIT, but InsightFace's official model-zoo terms restrict pretrained model weights to non-commercial research use. This project is personal/non-commercial only; do not redistribute/use commercially without separate permission. The HF mirror's repository metadata says MIT; that metadata does not override the original InsightFace pretrained-model terms.

## BiSeNet ResNet18 v2 face parser

- File: `face_parser/resnet18_v2.onnx`
- Source: https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx
- SHA-256 currently pinned in `tools/download_models.py`.
- Implementation code: MIT.
- Weights trained on CelebAMask-HQ; upstream states dataset/weights are for non-commercial research only. Personal non-commercial use only.
- 19 classes; input RGB 512x512 with ImageNet mean/std normalization.
- Current upstream reports the ResNet18 ONNX file around 53 MB (not 14 MB); archive size estimate must use actual built output.

No PyTorch is included in runtime requirements or the Windows build.
