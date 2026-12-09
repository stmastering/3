from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QSlider, QStatusBar, QToolBar, QVBoxLayout,
    QWidget, QSpinBox,
)

from ui.worker import ProcessWorker
from ui.image_view import ImageView


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Retouch Studio")
        self.resize(1440, 900)
        self.original: np.ndarray | None = None
        self.result: np.ndarray | None = None
        self.source_path: Path | None = None
        self.worker: ProcessWorker | None = None
        self.last_skin_mask: np.ndarray | None = None
        self.last_defect_mask: np.ndarray | None = None
        self._build_ui()
        self.setAcceptDrops(True)

    def _build_ui(self) -> None:
        toolbar = QToolBar("Основные инструменты")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.open_action = QAction("Открыть", self)
        self.open_action.triggered.connect(self.open_image)
        toolbar.addAction(self.open_action)
        self.process_action = QAction("Обработать", self)
        self.process_action.triggered.connect(self.process_image)
        toolbar.addAction(self.process_action)
        self.compare_action = QAction("Оригинал", self)
        self.compare_action.setCheckable(True)
        self.compare_action.toggled.connect(self.show_original)
        toolbar.addAction(self.compare_action)
        save_action = QAction("Сохранить", self)
        save_action.triggered.connect(self.save_image)
        toolbar.addAction(save_action)
        self.batch_action = QAction("Пакетная обработка", self)
        self.batch_action.triggered.connect(self.start_batch)
        toolbar.addAction(self.batch_action)

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        left = QFrame()
        left.setObjectName("SidePanel")
        left.setFixedWidth(250)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(14, 14, 14, 14)
        left_layout.addWidget(QLabel("ИНСТРУМЕНТЫ"))
        self.heal_check = QCheckBox("Включить чистку пятен")
        self.heal_check.setChecked(True)
        left_layout.addWidget(self.heal_check)
        self.smooth_check = QCheckBox("Включить сглаживание")
        self.smooth_check.setChecked(True)
        left_layout.addWidget(self.smooth_check)
        left_layout.addSpacing(14)
        self.sensitivity = self._add_slider(left_layout, "Чувствительность дефектов", 20, 45, 30)
        self.strength = self._add_slider(left_layout, "Сила сглаживания", 0, 100, 60)
        self.texture = self._add_slider(left_layout, "Поры / текстура", 0, 100, 45)
        left_layout.addStretch(1)

        center = QVBoxLayout()
        self.preview = ImageView()
        center.addWidget(self.preview, 1)
        self.info = QLabel("Перетащите фотографию в окно или нажмите «Открыть»")
        self.info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        center.addWidget(self.info)

        right = QFrame()
        right.setObjectName("SidePanel")
        right.setFixedWidth(220)
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("РЕЖИМ ПРОСМОТРА"))
        self.mask_skin = QCheckBox("Показать маску кожи")
        self.mask_skin.toggled.connect(self.show_skin_mask)
        right_layout.addWidget(self.mask_skin)
        self.mask_defects = QCheckBox("Показать маску дефектов")
        self.mask_defects.toggled.connect(self.show_defect_mask)
        right_layout.addWidget(self.mask_defects)
        right_layout.addSpacing(18)
        right_layout.addWidget(QLabel("Качество JPEG"))
        self.jpeg_quality = QSpinBox()
        self.jpeg_quality.setRange(70, 100)
        self.jpeg_quality.setValue(95)
        right_layout.addWidget(self.jpeg_quality)
        right_layout.addStretch(1)

        layout.addWidget(left)
        layout.addLayout(center, 1)
        layout.addWidget(right)
        self.setCentralWidget(root)
        status = QStatusBar()
        self.setStatusBar(status)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(180)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        status.addPermanentWidget(self.progress)

    @staticmethod
    def _add_slider(layout: QVBoxLayout, title: str, minimum: int, maximum: int, value: int) -> QSlider:
        layout.addWidget(QLabel(title))
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        label = QLabel(str(value / 10 if maximum <= 45 else value / 100))
        slider.valueChanged.connect(
            lambda v, target=label, scale=(10 if maximum <= 45 else 100):
            target.setText(f"{v / scale:.2f}")
        )
        layout.addWidget(slider)
        layout.addWidget(label)
        return slider

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Открыть фотографию", "",
            "Изображения (*.jpg *.jpeg *.png *.tif *.tiff *.bmp)"
        )
        if filename:
            self.load_image(Path(filename))

    def load_image(self, path: Path) -> None:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            QMessageBox.warning(self, "Ошибка", "Не удалось открыть изображение.")
            return
        self.original = image
        self.result = None
        self.last_skin_mask = None
        self.last_defect_mask = None
        self.mask_skin.setChecked(False)
        self.mask_defects.setChecked(False)
        self.source_path = path
        self.preview.set_bgr(image)
        self.info.setText(f"{path.name} · {image.shape[1]} × {image.shape[0]}")
        self.statusBar().showMessage("Фотография загружена")

    def _processing_params(self) -> dict:
        return {
            "sensitivity": self.sensitivity.value() / 10.0,
            "smoothing_enabled": self.smooth_check.isChecked(),
            "healing_enabled": self.heal_check.isChecked(),
            "smoothing_strength": self.strength.value() / 100.0,
            "texture_keep": self.texture.value() / 100.0,
        }

    def process_image(self) -> None:
        if self.original is None or (self.worker is not None and self.worker.isRunning()):
            return
        self._set_busy(True)
        self.statusBar().showMessage("Обработка…")
        self.worker = ProcessWorker(
            image=self.original.copy(), params=self._processing_params(),
            jpeg_quality=self.jpeg_quality.value()
        )
        self.worker.image_ready.connect(self._on_image_ready)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.start()

    def _on_image_ready(self, image, skin_mask, defect_mask, face_count: int) -> None:
        self.result = image
        self.last_skin_mask = skin_mask
        self.last_defect_mask = defect_mask
        self.preview.set_bgr(self.result)
        self.compare_action.setChecked(False)
        status = f"Обнаружено лиц: {face_count}" if face_count else "Лицо не распознано — ретушь не применена"
        self.info.setText(status)
        self.statusBar().showMessage("Обработка завершена")
        self._set_busy(False)

    def _on_worker_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Ошибка обработки", message)
        self.statusBar().showMessage("Обработка не выполнена")
        self._set_busy(False)

    def start_batch(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с фотографиями")
        if not folder:
            return
        self.progress.setValue(0)
        self._set_busy(True)
        self.statusBar().showMessage("Пакетная обработка…")
        self.worker = ProcessWorker(
            folder=Path(folder), params=self._processing_params(),
            jpeg_quality=self.jpeg_quality.value()
        )
        self.worker.progress.connect(self._on_batch_progress)
        self.worker.batch_done.connect(self._on_batch_done)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.start()

    def _on_batch_progress(self, current: int, total: int, filename: str) -> None:
        self.progress.setValue(int(current * 100 / max(total, 1)))
        self.statusBar().showMessage(f"Обработка {current}/{total}: {filename}")

    def _on_batch_done(self, output_dir: str, succeeded: int, failed: int) -> None:
        self._set_busy(False)
        self.progress.setValue(100)
        self.statusBar().showMessage(f"Готово: {succeeded}, ошибок: {failed}")
        QMessageBox.information(
            self, "Пакетная обработка",
            f"Успешно: {succeeded}\\nОшибок: {failed}\\nРезультаты: {output_dir}"
        )
    def _set_busy(self, busy: bool) -> None:
        self.open_action.setEnabled(not busy)
        self.process_action.setEnabled(not busy)
        self.batch_action.setEnabled(not busy)
        self.setAcceptDrops(not busy)

    def show_original(self, checked: bool) -> None:
        if self.original is not None:
            self.preview.set_bgr(self.original if checked or self.result is None else self.result)

    def save_image(self) -> None:
        if self.result is None:
            QMessageBox.information(self, "Сохранение", "Сначала обработайте фотографию.")
            return
        filename, selected = QFileDialog.getSaveFileName(
            self, "Сохранить результат", "",
            "JPEG (*.jpg *.jpeg);;PNG (*.png)"
        )
        if not filename:
            return
        if not Path(filename).suffix:
            filename += ".jpg" if selected.startswith("JPEG") else ".png"
        ext = Path(filename).suffix.lower()
        params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality.value()] if ext in (".jpg", ".jpeg") else []
        if not cv2.imwrite(filename, self.result, params):
            QMessageBox.warning(self, "Ошибка", "Не удалось сохранить файл.")
        else:
            self.statusBar().showMessage(f"Сохранено: {filename}")

    def _show_mask(self, attribute: str) -> None:
        if self.original is None or self.result is None:
            return
        mask = self.last_skin_mask if attribute == "skin_mask" else self.last_defect_mask
        if mask is None:
            self.statusBar().showMessage("Сначала выполните обработку.")
            return
        overlay = self.original.astype(np.float32)
        tint = np.zeros_like(overlay)
        if attribute == "skin_mask":
            tint[:, :, 1] = 255
        else:
            tint[:, :, 2] = 255
        alpha = (mask.astype(np.float32) / 255.0 * 0.48)[..., None]
        display = np.clip(overlay * (1.0 - alpha) + tint * alpha, 0, 255).astype(np.uint8)
        self.preview.set_bgr(display)

    def show_skin_mask(self, checked: bool) -> None:
        if checked:
            self.mask_defects.setChecked(False)
            self._show_mask("skin_mask")
        elif self.result is not None:
            self.preview.set_bgr(self.result)

    def show_defect_mask(self, checked: bool) -> None:
        if checked:
            self.mask_skin.setChecked(False)
            self._show_mask("defect_mask")
        elif self.result is not None:
            self.preview.set_bgr(self.result)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if urls:
            self.load_image(Path(urls[0].toLocalFile()))
