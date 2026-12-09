# Third-party model notices

Retouch Studio bundles or can bundle the following models:

- YuNet face detector — MIT, Copyright (c) 2020 Shiqi Yu.
  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- BiSeNet face parser implementation — MIT, Copyright (c) 2024-2026
  Yakhyokhuja Valikhujaev.
  https://github.com/yakhyo/face-parsing
  Its released weights were trained on CelebAMask-HQ. The dataset terms state
  non-commercial research use only; this project is limited to personal and
  educational non-commercial use.
- LaMa ONNX model/export — Apache-2.0, Copyright (c) 2021 Samsung Research.
  Export: Carve/LaMa-ONNX.
  https://huggingface.co/Carve/LaMa-ONNX

The full license texts are in this directory. The ONNX model files are
downloaded separately by tools/download_models.py and verified by SHA-256.
