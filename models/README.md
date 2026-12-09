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

## Large-defect inpainting

LaMa is not bundled yet. It will only be integrated after its exact checkpoint
and applicable license/redistribution terms are pinned and documented.
