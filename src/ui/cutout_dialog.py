"""Brush correction, matte refinement and non-destructive PNG export."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..ai.cutout import (
    CutoutOptions,
    bounds,
    composite,
    load_backdrop,
    refine_mask,
    save_cutout,
)
from ..core.runtime import low_memory
from ..utils.pixels import blend_pixels, output_pixels
from .image_picker_dialog import pick_images
from .local_grading import LocalGradeControls
from .mask_canvas import MaskCanvas
from .ui_utils import WheelBlocker


def _proof(image, alpha, options, overlay, backdrop, source_alpha, cancelled):
    """Keep the entire image navigable while indicating the output crop."""
    crop = None
    if options.crop:
        x, y, x2, y2 = bounds(alpha, options)
        h, w = alpha.shape
        crop = (x / w, y / h, (x2 - x) / w, (y2 - y) / h)
    if overlay:
        tint = np.full_like(image, (221, 175, 30))
        cv2.addWeighted(image, 0.55, tint, 0.45, 0, dst=tint)
        frame = blend_pixels(tint, image, alpha)
        if options.mode == "local":
            frame = output_pixels(frame, source_alpha, ".png")
    else:
        frame = composite(
            image,
            alpha,
            replace(options, crop=False),
            backdrop=backdrop,
            source_alpha=source_alpha,
            cancelled=cancelled,
        )
    return frame, crop


class _Render(QThread):
    def __init__(
        self,
        kind,
        image,
        mask,
        options,
        strokes,
        scale=1,
        overlay=False,
        path=None,
        source_alpha=None,
    ):
        super().__init__()
        self.kind, self.image, self.mask = kind, image, mask
        self.source_alpha = source_alpha
        self.options, self.strokes = options, tuple(strokes)
        self.scale, self.overlay, self.path = scale, overlay, path
        self.backdrop = None
        self.result = None
        self.error = None

    def run(self):
        try:
            if self.kind == "export":
                self.result = save_cutout(
                    self.path,
                    self.image,
                    self.mask,
                    self.options,
                    self.strokes,
                    source_alpha=self.source_alpha,
                    cancelled=self.isInterruptionRequested,
                )
                return
            alpha = refine_mask(self.mask, self.options, self.strokes, self.scale)
            if self.isInterruptionRequested():
                return
            if self.kind == "apply":
                # Keep the original canvas and all soft edge levels for reuse.
                bounds(alpha, self.options)
                self.result = alpha
            else:
                bounds(alpha, self.options)
                if self.options.mode == "photo" and self.backdrop is None:
                    self.backdrop = load_backdrop(self.options, alpha.shape)
                self.result = _proof(
                    self.image,
                    alpha,
                    self.options,
                    self.overlay,
                    self.backdrop,
                    self.source_alpha,
                    self.isInterruptionRequested,
                )
        except InterruptedError:
            self.error = "已取消"
        except Exception as exc:  # noqa: BLE001 - report codec and filesystem errors in the dialog
            self.error = str(exc) or type(exc).__name__


class CutoutDialog(QDialog):
    def __init__(
        self,
        image,
        mask,
        source,
        parent=None,
        *,
        preserve_mask=False,
        source_alpha=None,
        local=False,
        recipes=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("主体修整 · 抠图、换背景与局部调色")
        self.resize(1000, 650)
        self.setMinimumSize(770, 520)
        self.image, self.mask, self.source = image, mask, Path(source)
        self.source_alpha = self.proxy_alpha = source_alpha
        self.selection = None
        self.worker = None
        self._closing = self._dirty = False
        self.strokes, self.redo = [], []
        self.color = QColor("#ffffff")
        self.photo = None
        self._backdrop = None
        self._blocker = WheelBlocker(self)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(55)
        self._timer.timeout.connect(self._preview)
        h, w = mask.shape
        self._scale = min(1, (720 if low_memory() else 1120) / max(w, h))
        if self._scale < 1:
            size = max(1, round(w * self._scale)), max(1, round(h * self._scale))
            self.proxy = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
            self.proxy_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            if source_alpha is not None:
                self.proxy_alpha = cv2.resize(source_alpha, size)
        else:
            self.proxy, self.proxy_mask = image, mask
        self._setup(recipes or {})
        if local:
            self.mode.setCurrentIndex(self.mode.findData("local"))
        if preserve_mask:
            # Do not soften an existing matte a second time on reopen.
            self.feather.setValue(0)
        self._request()

    def _pixels(self, low, high, value):
        control = QSpinBox()
        control.setRange(low, high)
        control.setValue(value)
        control.setSuffix(" px")
        control.installEventFilter(self._blocker)
        return control

    def _setup(self, recipes):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        self.controls = QWidget()
        layout = QHBoxLayout(self.controls)
        layout.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        bar = QHBoxLayout()
        self.brushes = QButtonGroup(self)
        self.add = QPushButton("补选")
        self.erase = QPushButton("擦除")
        for button in (self.add, self.erase):
            button.setCheckable(True)
            button.setStyleSheet(
                "QPushButton:checked { background: #196399; border-color: #70caff; }"
            )
            self.brushes.addButton(button)
            bar.addWidget(button)
        self.add.setChecked(True)
        bar.addWidget(QLabel("半径"))
        self.radius = self._pixels(
            1, 4096, max(1, min(256, max(self.mask.shape) // 50))
        )
        bar.addWidget(self.radius)
        bar.addStretch()
        self.undo_btn = QPushButton("撤销")
        self.redo_btn = QPushButton("重做")
        for button, key, callback in (
            (self.undo_btn, QKeySequence.Undo, self._undo),
            (self.redo_btn, QKeySequence.Redo, self._redo),
        ):
            button.clicked.connect(callback)
            QShortcut(key, self, activated=callback)
            bar.addWidget(button)
        left.addLayout(bar)
        self.canvas = MaskCanvas(self.mask.shape)
        self.canvas.painted.connect(self._painted)
        self.radius.valueChanged.connect(self._brush)
        self.add.toggled.connect(self._brush)
        self._brush()
        left.addWidget(self.canvas, 1)
        view = QHBoxLayout()
        self.overlay = QCheckBox("在原图上显示选区")
        view.addWidget(self.overlay)
        view.addStretch()
        self.before_btn = QPushButton("按住看原图")
        self.before_btn.setToolTip("按住对照进入工具时的画面，松开查看效果")
        self.before_btn.pressed.connect(
            lambda: self.canvas.compare(self.proxy, self.proxy_alpha)
        )
        self.before_btn.released.connect(self.canvas.compare)
        view.addWidget(self.before_btn)
        self.zoom = QLabel("1.0×")
        self.canvas.zoom_changed.connect(lambda z: self.zoom.setText(f"{z:.1f}×"))
        view.addWidget(self.zoom)
        fit = QPushButton("适应窗口")
        fit.clicked.connect(self.canvas.fit)
        view.addWidget(fit)
        left.addLayout(view)
        layout.addLayout(left, 1)

        sidebar = QWidget()
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setFixedWidth(278)
        scroll.setWidgetResizable(True)
        scroll.setWidget(sidebar)
        right = QVBoxLayout(sidebar)
        right.setContentsMargins(0, 0, 0, 0)
        output = QGroupBox("效果与输出")
        form = self.effect_form = QFormLayout(output)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.mode = QComboBox()
        self.mode.installEventFilter(self._blocker)
        for label, mode in [
            ("透明背景", "transparent"),
            ("纯色背景", "solid"),
            ("背景虚化", "blur"),
            ("照片背景", "photo"),
            ("局部调色", "local"),
            ("黑白蒙版", "mask"),
        ]:
            self.mode.addItem(label, mode)
        form.addRow("效果", self.mode)
        self.color_btn = QPushButton()
        self.color_btn.clicked.connect(self._choose_color)
        self._update_color()
        form.addRow("底色", self.color_btn)
        self.blur = self._pixels(1, 160, 24)
        form.addRow("虚化半径", self.blur)
        self.photo_btn = QPushButton("选择照片…")
        self.photo_btn.clicked.connect(self._choose_photo)
        form.addRow("背景照片", self.photo_btn)
        self.anchor = QComboBox()
        self.anchor.installEventFilter(self._blocker)
        for title, center in [
            ("居中", (0.5, 0.5)),
            ("靠上", (0.5, 0.0)),
            ("靠下", (0.5, 1.0)),
            ("靠左", (0.0, 0.5)),
            ("靠右", (1.0, 0.5)),
        ]:
            self.anchor.addItem(title, center)
        form.addRow("对齐", self.anchor)
        self.local = LocalGradeControls(recipes)
        self.local.changed.connect(self._request)
        form.addRow(self.local)
        right.addWidget(output)

        edge = QGroupBox("边缘与裁剪")
        options = QFormLayout(edge)
        options.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.invert = QCheckBox("反转初始选区")
        options.addRow(self.invert)
        self.offset = self._pixels(-32, 32, 0)
        self.offset.setToolTip("负值收缩，正值扩展")
        options.addRow("边缘扩展", self.offset)
        self.feather = self._pixels(0, 64, 2)
        options.addRow("羽化半径", self.feather)
        self.clean = QCheckBox("清理边缘杂色")
        self.clean.setChecked(True)
        self.clean.setToolTip("用附近的主体色减轻羽化边缘残留的旧背景颜色")
        options.addRow(self.clean)
        self.crop = QCheckBox("裁剪至主体范围")
        options.addRow(self.crop)
        self.padding = self._pixels(0, 4096, 12)
        options.addRow("四周留白", self.padding)
        right.addWidget(edge)
        right.addStretch()
        help_label = QLabel(
            "左键修整，右键擦除。滚轮缩放，中键平移。预览按比例缩小，导出保留原图细节。"
        )
        help_label.setWordWrap(True)
        help_label.setStyleSheet("color: #abb7c4; padding: 4px;")
        right.addWidget(help_label)
        layout.addWidget(scroll)
        root.addWidget(self.controls, 1)

        footer = QHBoxLayout()
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self.status, 1)
        self.stop_btn = QPushButton("关闭")
        self.stop_btn.clicked.connect(self._stop_or_close)
        footer.addWidget(self.stop_btn)
        self.apply_btn = QPushButton("更新选区")
        self.apply_btn.setToolTip("将修整后的选区用于 3D 生成，保留半透明边缘和原图")
        self.apply_btn.clicked.connect(lambda: self._start("apply"))
        footer.addWidget(self.apply_btn)
        self.save_btn = QPushButton("导出 PNG…")
        self.save_btn.setProperty("primary", True)
        self.save_btn.clicked.connect(self._save)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.mode.currentIndexChanged.connect(self._request)
        self.anchor.currentIndexChanged.connect(self._request)
        for check in (self.overlay, self.invert, self.crop, self.clean):
            check.toggled.connect(self._request)
        for spin in (self.offset, self.feather, self.blur, self.padding):
            spin.valueChanged.connect(self._request)

    def _brush(self):
        self.canvas.add = self.add.isChecked()
        self.canvas.radius = self.radius.value()
        self.canvas.update()

    def _painted(self, stroke):
        self.strokes.append(stroke)
        self.redo.clear()
        self._request()

    def _undo(self):
        if self.strokes and self.controls.isEnabled():
            self.redo.append(self.strokes.pop())
            self._request()

    def _redo(self):
        if self.redo and self.controls.isEnabled():
            self.strokes.append(self.redo.pop())
            self._request()

    def _update_color(self):
        fg = "#1b2028" if self.color.lightness() > 140 else "white"
        self.color_btn.setText(self.color.name().upper())
        self.color_btn.setStyleSheet(
            f"QPushButton:enabled {{ background: {self.color.name()}; color: {fg}; }}"
        )

    def _choose_color(self):
        color = QColorDialog.getColor(self.color, self, "选择背景颜色")
        if color.isValid():
            self.color = color
            self._update_color()
            self._request()

    def _choose_photo(self):
        paths = pick_images(
            getattr(self.parent(), "image_db", None), multi_select=False, parent=self
        )
        if paths:
            self.photo = paths[0]
            self._backdrop = None
            self.photo_btn.setToolTip(self.photo)
            self.photo_btn.setText(
                self.photo_btn.fontMetrics().elidedText(
                    Path(self.photo).name, Qt.ElideMiddle, 110
                )
            )
            self._request()

    def _options(self):
        return CutoutOptions(
            mode=self.mode.currentData(),
            color=self.color.getRgb()[:3],
            photo=self.photo,
            anchor=self.anchor.currentData(),
            invert=self.invert.isChecked(),
            offset=self.offset.value(),
            feather=self.feather.value(),
            clean_edges=self.clean.isChecked(),
            blur=self.blur.value(),
            crop=self.crop.isChecked(),
            padding=self.padding.value(),
            local=self.local.settings() if self.mode.currentData() == "local" else None,
        )

    def _message(self, text):
        self.status.setText(
            self.status.fontMetrics().elidedText(
                text, Qt.ElideMiddle, max(250, self.status.width())
            )
        )
        self.status.setToolTip(text)

    def _request(self):
        self._dirty = True
        self.undo_btn.setEnabled(bool(self.strokes))
        self.redo_btn.setEnabled(bool(self.redo))
        mode = self.mode.currentData()
        self.effect_form.setRowVisible(self.color_btn, mode == "solid")
        self.effect_form.setRowVisible(self.blur, mode == "blur")
        self.effect_form.setRowVisible(self.photo_btn, mode == "photo")
        self.effect_form.setRowVisible(self.anchor, mode == "photo")
        self.effect_form.setRowVisible(self.local, mode == "local")
        self.clean.setVisible(mode in ("transparent", "solid", "photo"))
        self.clean.setEnabled(self.feather.value() > 0)
        self.padding.setEnabled(self.crop.isChecked())
        self.apply_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self._timer.start()

    def _preview(self):
        if self.worker is None and self._dirty and not self._closing:
            self._dirty = False
            self._start("preview")

    def _save(self):
        tag = {"mask": "mask", "local": "local"}.get(self.mode.currentData(), "cutout")
        name = self.source.with_name(f"{self.source.stem}_{tag}.png")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 PNG 副本（同名自动编号）",
            str(name),
            "PNG (*.png)",
            options=QFileDialog.DontConfirmOverwrite,
        )
        if path:
            self._start("export", path)

    def _start(self, kind, path=None):
        if self.worker is not None or self._closing:
            return
        if kind == "preview":
            self.worker = _Render(
                kind,
                self.proxy,
                self.proxy_mask,
                self._options().scaled(self._scale),
                self.strokes,
                self._scale,
                self.overlay.isChecked(),
                source_alpha=self.proxy_alpha,
            )
            if self._backdrop and self._backdrop[:2] == (
                self.photo,
                self.anchor.currentData(),
            ):
                self.worker.backdrop = self._backdrop[2]
        else:
            self.controls.setEnabled(False)
            self.apply_btn.setEnabled(False)
            self.save_btn.setEnabled(False)
            self.stop_btn.setText("取消")
            self._message("正在处理原尺寸选区…")
            self.worker = _Render(
                kind,
                self.image,
                self.mask,
                self._options(),
                self.strokes,
                path=path,
                source_alpha=self.source_alpha,
            )
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _finished(self):
        job, self.worker = self.worker, None
        job.deleteLater()
        if self._closing:
            super().reject()
            return
        if self._dirty:
            self._preview()
            return
        self.controls.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.stop_btn.setText("关闭")
        valid = job.kind != "preview" or not job.error
        self.apply_btn.setEnabled(valid)
        self.save_btn.setEnabled(valid)
        if job.error:
            self._message(job.error)
            if job.kind == "preview":
                self.canvas.display(self.proxy, None)
        elif job.result is None:
            self._message("已取消")
        elif job.kind == "apply":
            self.selection = job.result
            self.accept()
        elif job.kind == "export":
            path, w, h = job.result
            self._message(f"已导出 {w}×{h} · {path}")
        else:
            if job.options.mode == "photo":
                self._backdrop = (job.options.photo, job.options.anchor, job.backdrop)
            self.canvas.display(*job.result)
            self._message(
                "虚线内为裁剪范围，重名自动编号"
                if self.crop.isChecked()
                else "局部调色将导出 PNG 副本，保留原图透明度"
                if job.options.mode == "local"
                else "仅导出副本，重名自动编号"
            )

    def _stop_or_close(self):
        if self.worker and self.worker.kind != "preview":
            self.worker.requestInterruption()
            self.stop_btn.setEnabled(False)
            self._message("正在取消…")
        else:
            self.reject()

    def done(self, code):
        self._timer.stop()
        if self.worker:
            self._closing = True
            self.worker.requestInterruption()
            self.setEnabled(False)
            self._message("正在等待后台任务结束…")
            return
        super().done(code)

    def closeEvent(self, event):
        if self.worker:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
