from __future__ import annotations

from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Signal

from app.pipeline import RetouchPipeline


class ProcessWorker(QThread):
    image_ready = Signal(object, object, object, int)
    progress = Signal(int, int, str)
    batch_done = Signal(str, int, int)
    failed = Signal(str)

    def __init__(self, image=None, params=None, folder: Path | None = None, jpeg_quality: int = 95):
        super().__init__()
        self.image = image
        self.params = params or {}
        self.folder = folder
        self.jpeg_quality = max(70, min(100, int(jpeg_quality)))

    def run(self) -> None:
        try:
            pipeline = RetouchPipeline()
            if self.folder is None:
                result = pipeline.process(self.image, **self.params)
                self.image_ready.emit(
                    result.image, result.skin_mask, result.defect_mask, len(result.faces)
                )
                return

            extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
            files = sorted(
                p for p in self.folder.iterdir()
                if p.is_file() and p.suffix.lower() in extensions
            )
            output_dir = self.folder / "RetouchStudio_Output"
            output_dir.mkdir(exist_ok=True)
            succeeded = 0
            failed = 0
            for index, path in enumerate(files, start=1):
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    failed += 1
                else:
                    try:
                        result = pipeline.process(image, **self.params)
                        destination = output_dir / path.name
                        save_params = (
                            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
                            if path.suffix.lower() in {".jpg", ".jpeg"} else []
                        )
                        if cv2.imwrite(str(destination), result.image, save_params):
                            succeeded += 1
                        else:
                            failed += 1
                    except Exception:
                        failed += 1
                self.progress.emit(index, len(files), path.name)
            self.batch_done.emit(str(output_dir), succeeded, failed)
        except Exception as exc:
            self.failed.emit(str(exc))
