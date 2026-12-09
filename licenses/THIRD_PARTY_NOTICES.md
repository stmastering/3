# Third-party model notices

- **SCRFD-500M ONNX** — pretrained model sourced from the InsightFace buffalo_s package, mirrored at https://huggingface.co/tonythethompson/insightface-buffalo-s-onnx . InsightFace code is MIT, but the official pretrained model terms specify non-commercial research use only. This project is personal/non-commercial; no commercial use or redistribution beyond applicable terms. The Hugging Face mirror's MIT metadata is not treated as overriding upstream model terms.
- **BiSeNet ResNet18 v2 ONNX** — implementation code MIT, https://github.com/yakhyo/face-parsing . Weights trained on CelebAMask-HQ, whose terms/upstream README restrict use to non-commercial research. Personal/non-commercial use only.
- **ONNX Runtime** — MIT.
- **OpenCV** — Apache-2.0.

Model files are fetched by tools/download_models.py and verified by SHA-256. No PyTorch is bundled.
