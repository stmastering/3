# Local model files

The runtime intentionally has no model downloader.

## Face detector — YuNet

Expected path: `detector/face_detection_yunet_2023mar.onnx`

Upstream: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

The OpenCV Zoo model directory is MIT licensed. Retain its license and
attribution when redistributing. The setup script downloads the actual Git LFS object through the media endpoint
and verifies its SHA-256 (`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`).

## Face parser — BiSeNet ResNet18 v2

Expected path: `face_parser/resnet18_v2.onnx`

Download: https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx

Upstream repository: https://github.com/yakhyo/face-parsing

The upstream project provides ONNX weights and documents:
- Code license: MIT.
- Training dataset: CelebAMask-HQ, described as non-commercial research only.
- Released weights were trained on that dataset.

This model is suitable for the project's personal, educational, non-commercial
scope, subject to the upstream dataset terms. It must not be used commercially.
Upstream release SHA-256:
`e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`

The parser adapter follows upstream ONNX inference preprocessing and expects
19 output classes. Input is RGB 512x512 with ImageNet mean/std normalization.

## Large-defect inpainting — LaMa ONNX

Expected path: `lama/lama_fp32.onnx`

Pinned download:
https://huggingface.co/Carve/LaMa-ONNX/resolve/a3ee2fca54baebec351b8fa7786154ffa7555aa6/lama_fp32.onnx

SHA-256:
`1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6`

- Model and ONNX export license: Apache-2.0.
- Export: Carve/LaMa-ONNX, FP32 export, ONNX opset 17.
- Fixed input: RGB image [1,3,512,512], float32 in 0..1.
- Mask: [1,1,512,512], float32; 1 means fill, 0 means preserve.
- Output: [1,3,512,512], float32 in 0..255.
- Runtime: ONNX Runtime CPU; no PyTorch dependency.

LaMa is loaded lazily and called only for large defect components. Each call
uses the relevant face context crop, not the full photograph.
