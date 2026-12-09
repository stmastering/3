# Local model files

The runtime intentionally has no model downloader.

## Face detector

Expected path: `detector/face_detection_yunet_2023mar.onnx`

Upstream: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

OpenCV Zoo explicitly licenses all files in this model directory under MIT.
Copy the model file from the upstream repository into the path above. The
upstream GitHub contents API may expose ONNX files as LFS pointers; use the
actual Git LFS/download artifact, not the small pointer text.

## Face parser

Expected path: `face_parser/bisenet_celebamask_hq.onnx`

The parser adapter expects a 19-class CelebAMask-HQ BiSeNet export. The
face-parsing.PyTorch repository's source code is MIT, but that source license
must not be treated as proof that any pretrained checkpoint, training data,
or third-party ONNX export has the same license. No parser weights are
redistributed until their exact artifact license is confirmed.
