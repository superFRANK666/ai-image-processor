"""Interactive batch export with a bounded preview and one serial work queue."""

from collections import Counter

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ..core.batch import FORMATS, ExportOptions
from .batch_queue import BatchQueue, BatchWorker
from .image_picker_dialog import pick_images
from .recipe_bar import add_recipes
from .ui_utils import WheelBlocker


class ExportPreview(QLabel):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(100)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.setAlignment(Qt.AlignCenter)
        self.setTextFormat(Qt.PlainText)
        self.setStyleSheet("background: #15191e; color: #aab5c1; border-radius: 4px;")
        self.frame = None
        self.reset()

    def reset(self, text="选择照片后预览效果"):
        self.frame = None
        self.setText(text)
        self.setToolTip("")
        self.update()

    def display(self, array):
        h, w, channels = array.shape
        if channels == 4:
            array = array[:, :, [2, 1, 0, 3]].copy()
        fmt = QImage.Format_RGBA8888 if channels == 4 else QImage.Format_BGR888
        self.frame = QPixmap.fromImage(QImage(array.data, w, h, array.strides[0], fmt))
        self.setText("")
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.frame is not None:
            size = self.frame.size().boundedTo(self.size())
            rect = self.frame.rect()
            rect.setSize(self.frame.size().scaled(size, Qt.KeepAspectRatio))
            rect.moveCenter(self.rect().center())
            with QPainter(self) as painter:
                painter.setRenderHint(QPainter.SmoothPixmapTransform)
                painter.drawPixmap(rect, self.frame)


class BatchDialog(QDialog):
    def __init__(self, parent, paths=()):
        super().__init__(parent)
        self.setWindowTitle("批量导出")
        self.resize(950, 640)
        self.setMinimumSize(760, 510)
        self.setAcceptDrops(True)
        self.queue = BatchQueue(self)
        self.worker = None
        self._pending = None
        self._busy = False
        self._closing = False
        self._preview_id = 0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(160)
        self._timer.timeout.connect(self._preview)
        self._blocker = WheelBlocker(self)
        self._setup(parent)
        self._sync()
        if paths:
            self.add_inputs(paths)

    def _setup(self, editor):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)
        self.controls = QWidget()
        grid = QHBoxLayout(self.controls)
        grid.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        tools = QHBoxLayout()
        for title, handler in [
            ("添加照片", self._choose),
            ("添加文件夹", self._folder),
            ("移除选中", self._remove),
            ("清空", lambda: self._replace([])),
        ]:
            button = QPushButton(title)
            button.clicked.connect(handler)
            tools.addWidget(button)
        left.addLayout(tools)
        self.empty = QLabel("将照片或文件夹拖到此处\n\n也可以从本地或图库添加")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setStyleSheet(
            "color: #aab5c1; border: 1px dashed #55606d; border-radius: 6px;"
        )
        left.addWidget(self.empty, 1)
        self.table = QTableView()
        self.table.setModel(self.queue)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setTextElideMode(Qt.ElideMiddle)
        self.table.setStyleSheet("""
            QTableView {border: 1px solid #404851; selection-background-color: #24486a;}
            QHeaderView::section {background: #303740; border: 0; padding: 7px; color: #d6dce5;}
        """)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        header.resizeSection(1, 80)
        self.table.selectionModel().currentRowChanged.connect(self._changed)
        left.addWidget(self.table, 1)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.PlainText)
        self.detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.addWidget(self.detail)
        grid.addLayout(left, 3)
        settings = QGroupBox("导出副本")
        right = QVBoxLayout(settings)
        self.proof = ExportPreview()
        right.addWidget(self.proof, 1)
        self.filename = QLabel()
        self.filename.setTextFormat(Qt.PlainText)
        self.filename.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        right.addWidget(self.filename)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.grade = QComboBox()
        if editor._current_params is not None:
            self.grade.addItem("当前调色参数", editor._current_params)
        self.grade.addItem("仅转换格式与尺寸")
        self.grade.addItem("逐张自动曲线", "auto")
        add_recipes(self.grade, editor.color_panel.recipes.store.load())
        self.grade.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.grade.setMinimumContentsLength(10)
        self.grade.setToolTip("对磁盘上的每一张照片应用选择的配方。小图预览仅供参考。")
        form.addRow("调色", self.grade)
        self.format = QComboBox()
        for ext, label in FORMATS.items():
            self.format.addItem(label, ext)
        self.quality = QSpinBox()
        self.quality.setRange(1, 100)
        self.quality.setValue(92)
        self.quality.setPrefix("质量 ")
        formats = QHBoxLayout()
        formats.addWidget(self.format)
        formats.addWidget(self.quality)
        form.addRow("格式", formats)
        self.edge = QSpinBox()
        self.edge.setRange(0, 65535)
        self.edge.setSpecialValueText("原尺寸")
        self.edge.setSuffix(" px")
        self.edge.setToolTip("按比例缩小，较小的原图不会被放大。输入 0 保留原尺寸。")
        form.addRow("最长边", self.edge)
        self.suffix = QLineEdit("_edited")
        self.suffix.setMaxLength(32)
        self.suffix.setPlaceholderText("留空沿用原名")
        form.addRow("名称后缀", self.suffix)
        self.conflict = QComboBox()
        self.conflict.addItems(["自动编号", "跳过同名文件"])
        form.addRow("遇到重名", self.conflict)
        right.addLayout(form)
        self.note = QLabel()
        self.note.setStyleSheet("color: #aab5c1; font-size: 12px;")
        self.note.setWordWrap(True)
        right.addWidget(self.note)
        grid.addWidget(settings, 2)
        root.addWidget(self.controls, 1)
        self.destination = QWidget()
        directory = QHBoxLayout(self.destination)
        directory.setContentsMargins(0, 0, 0, 0)
        directory.addWidget(QLabel("输出目录"))
        self.output = QLineEdit()
        self.output.setPlaceholderText("默认保存到第一张原片旁的「导出」文件夹")
        directory.addWidget(self.output)
        browse = QPushButton("选择目录")
        browse.clicked.connect(self._choose_output)
        directory.addWidget(browse)
        root.addWidget(self.destination)
        self.progress = QProgressBar()
        self.progress.hide()
        root.addWidget(self.progress)
        footer = QHBoxLayout()
        self.status = QLabel("保留原片，不覆盖同名文件")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self.status, 1)
        self.open_btn = QPushButton("查看副本")
        self.open_btn.clicked.connect(self._open_output)
        self.open_btn.hide()
        footer.addWidget(self.open_btn)
        self.retry_btn = QPushButton("仅重试未完成")
        self.retry_btn.clicked.connect(lambda: self._export(True))
        footer.addWidget(self.retry_btn)
        self.stop_btn = QPushButton("关闭")
        self.stop_btn.clicked.connect(self._stop_or_close)
        footer.addWidget(self.stop_btn)
        self.start_btn = QPushButton("开始导出")
        self.start_btn.setProperty("primary", True)
        self.start_btn.clicked.connect(lambda: self._export(False))
        footer.addWidget(self.start_btn)
        root.addLayout(footer)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        for widget in (self.grade, self.format, self.edge, self.quality, self.conflict):
            widget.installEventFilter(self._blocker)
        for combo in (self.grade, self.format):
            combo.currentIndexChanged.connect(self._changed)
        self.quality.valueChanged.connect(self._changed)
        self.edge.valueChanged.connect(self._changed)
        self.suffix.textChanged.connect(self._changed)
        self.output.textChanged.connect(self._sync)
        self._changed()

    def _choose(self):
        paths = pick_images(self.parent().image_db, multi_select=True, parent=self)
        if paths:
            self.add_inputs(paths)

    def _folder(self):
        path = QFileDialog.getExistingDirectory(self, "添加文件夹（不含子目录）")
        if path:
            self.add_inputs([path])

    def _choose_output(self):
        folder = QFileDialog.getExistingDirectory(
            self, "选择输出目录", self.output.text()
        )
        if folder:
            self.output.setText(folder)

    def _open_output(self):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._last_output))):
            self._message("无法打开输出目录，请检查目录是否存在")

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if not self._busy and urls and all(u.isLocalFile() for u in urls):
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_inputs(
            [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        )
        event.acceptProposedAction()

    def add_inputs(self, paths):
        if paths and not self._busy:
            self._message("正在读取文件列表…")
            self._schedule("collect", list(paths))

    def _remove(self):
        rows = {index.row() for index in self.table.selectionModel().selectedRows()}
        self._replace([p for i, p in enumerate(self.queue.paths) if i not in rows])

    def _replace(self, paths):
        self.queue.set_paths(paths)
        if paths:
            if not self.output.text():
                self.output.setText(str(paths[0].parent / "导出"))
            self.table.selectRow(0)
        else:
            self.open_btn.hide()
        self._message(f"共 {len(paths)} 张，保留原片")
        self._sync()
        self._changed()

    def _options(self, preview=False):
        grade = self.grade.currentData()
        return ExportOptions(
            output="." if preview else self.output.text().strip(),
            params=None if grade == "auto" else grade,
            automatic=grade == "auto",
            format=self.format.currentData(),
            quality=self.quality.value(),
            max_edge=self.edge.value(),
            suffix=self.suffix.text(),
            skip_existing=bool(self.conflict.currentIndex()),
        )

    def _sync(self):
        available = bool(self.queue.paths)
        self.empty.setVisible(not available)
        self.table.setVisible(available)
        self.controls.setEnabled(not self._busy)
        self.destination.setEnabled(not self._busy)
        self.progress.setVisible(self._busy)
        self.stop_btn.setText("取消任务" if self._busy else "关闭")
        self.stop_btn.setEnabled(True)
        ready = available and not self._busy and bool(self.output.text().strip())
        self.start_btn.setEnabled(ready)
        self.start_btn.setText(
            f"导出全部 {len(self.queue.paths)} 张" if available else "开始导出"
        )
        self.retry_btn.setVisible(
            not self._busy
            and bool(self.queue.results)
            and bool(self.queue.unfinished())
        )
        self.retry_btn.setEnabled(ready)

    def _message(self, text):
        self.status.setText(
            self.status.fontMetrics().elidedText(
                text, Qt.ElideRight, max(220, self.status.width())
            )
        )
        self.status.setToolTip(text)

    def _selected(self):
        index = self.table.currentIndex()
        return self.queue.paths[index.row()] if index.isValid() else None

    def _changed(self):
        self._timer.stop()
        self._preview_id += 1
        if self._pending and self._pending[0] == "preview":
            self._pending = None
        self.quality.setEnabled(self.format.currentData() != "png")
        transparency = (
            "透明区域合成白底" if self.format.currentData() == "jpg" else "保留透明度"
        )
        self.note.setText(f"小图预览 · {transparency} · 不复制原片元数据")
        self.proof.reset()
        self.detail.clear()
        self.filename.clear()
        path = self._selected()
        if not path or self._busy or self._closing:
            return
        result = self.queue.results.get(path)
        info = str(result.target or result.message) if result else str(path)
        if result and result.size:
            w, h = result.size
            info = f"{w}×{h} · {result.bytes_written / 1024:.1f} KiB · {info}"
        self.detail.setText(
            self.detail.fontMetrics().elidedText(
                info, Qt.ElideMiddle, self.detail.width()
            )
        )
        self.detail.setToolTip(info)
        try:
            name = "名称示例 · " + self._options(preview=True).filename(path)
        except ValueError as exc:
            self.proof.reset(str(exc))
            return
        self.filename.setText(
            self.filename.fontMetrics().elidedText(
                name, Qt.ElideMiddle, self.filename.width()
            )
        )
        self.proof.reset("正在预览…")
        self._timer.start()

    def _preview(self):
        path = self._selected()
        if path and not self._busy and not self._closing:
            self._schedule("preview", [path], self._options(preview=True))

    def _export(self, retry):
        if self._busy:
            return
        try:
            options = self._options()
        except (ValueError, RuntimeError) as exc:
            self._message(str(exc))
            return
        paths = self.queue.unfinished() if retry else self.queue.paths.copy()
        if not paths:
            return
        self.queue.prepare(paths)
        self._counts = Counter()
        self._last_output = options.output
        self.open_btn.hide()
        self._message("准备导出…")
        self._schedule("export", paths, options)

    def _schedule(self, kind, paths, options=None):
        # The newest preview supersedes older requests. An export waits for
        # any in-flight decoder so large images never overlap in memory.
        if kind != "preview":
            self._timer.stop()
            self._busy = True
            self.progress.setRange(0, len(paths) if kind == "export" else 0)
            self.progress.setValue(0)
            self._sync()
        if self.worker is not None:
            self._pending = kind, paths, options
            return
        self.worker = BatchWorker(kind, paths, options)
        self.worker.ticket = self._preview_id
        self.worker.processing.connect(self._processing)
        self.worker.completed.connect(self._record)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _processing(self, path):
        self.queue.processing(path)
        self._message(f"正在导出 {path.name}")

    def _record(self, result):
        self.queue.record(result)
        self._counts[result.status] += 1
        self.progress.setValue(sum(self._counts.values()))

    def _finished(self):
        job, self.worker = self.worker, None
        job.deleteLater()
        if self._closing:
            super().reject()
            return
        if self._pending:
            pending, self._pending = self._pending, None
            self._schedule(*pending)
            return
        self._busy = False
        self._sync()
        if job.kind == "preview":
            if job.ticket == self._preview_id and not job.cancelled:
                if job.error or job.result is None:
                    self.proof.reset("无法预览，请检查图片")
                    self.proof.setToolTip(job.error or "")
                else:
                    self.proof.setToolTip("")
                    self.proof.display(job.result)
            return

        self.queue.processing(None)
        if job.error:
            self._message(job.error)
        elif job.kind == "collect":
            if job.result:
                self._replace([*self.queue.paths, *job.result])
                return
            self._message("已取消" if job.cancelled else "没有找到支持的照片")
        else:
            counts = self._counts
            self.open_btn.setVisible(counts["saved"] > 0)
            remaining = len(job.paths) - sum(counts.values())
            text = f"已导出 {counts['saved']}，跳过 {counts['skipped']}，失败 {counts['failed']}"
            self._message(f"{text}，未处理 {remaining}" if remaining else text)
        self._changed()

    def _stop_or_close(self):
        if not self._busy:
            self.reject()
            return
        if self._pending:
            self._pending = None
            self._busy = False
            self._sync()
            self._message("已取消，尚未开始处理")
            return
        self.worker.requestInterruption()
        self.stop_btn.setEnabled(False)
        self._message("取消中，已导出的副本会保留…")

    def done(self, code):
        self._timer.stop()
        if self.worker:
            self._closing = True
            self._pending = None
            self.worker.requestInterruption()
            self.setEnabled(False)
            self._message("等待当前文件安全关闭…")
            return
        super().done(code)

    def closeEvent(self, event):
        if self.worker:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
