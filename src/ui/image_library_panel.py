"""
图像库面板
显示已索引的图像和搜索结果
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QCursor, QDesktopServices, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..core.runtime import low_memory, models_enabled
from .library_filters import LibraryFilterButton
from .style_sheet import role

# 导入中文路径安全的图像IO函数 (使用相对导入)
from .thumbnails import load_thumbnail
from .ui_utils import ElidedLabel

# 类型检查时导入（不影响运行时）
if TYPE_CHECKING:
    from ..ai import ImageIndexDatabase


class LibraryPreview(QLabel):
    """Scale the cached image into the space left above the metadata."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumHeight(64)
        self.setMaximumHeight(204)

    def paintEvent(self, event):
        image = self.pixmap()
        if image.isNull():
            return super().paintEvent(event)
        target = image.rect()
        target.setSize(image.size().scaled(self.size(), Qt.KeepAspectRatio))
        target.moveCenter(self.rect().center())
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawPixmap(target, image)


class ImageThumbnailWidget(QWidget):
    """图像缩略图组件 (包含图片和文字)"""

    clicked = Signal(str)  # 图像路径
    double_clicked = Signal(str)
    rename_requested = Signal(str, str, str)  # id, old_name, new_name
    delete_requested = Signal(str)  # id

    def __init__(
        self, image_path: str, size: int = 120, name: str = "", img_id: str = ""
    ):
        super().__init__()
        self.image_path = image_path
        self.img_name = name
        self.img_id = img_id
        self.editable = True

        self.setFixedWidth(size + 10)
        self._setup_ui(size)

    def _setup_ui(self, size):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        # 图片容器
        self.img_label = QLabel()
        self.img_label.setFixedSize(size, size)
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setObjectName("tile")
        self.img_label.setCursor(Qt.PointingHandCursor)
        self._source = None
        self._load_thumbnail(120 if low_memory() else 202)
        layout.addWidget(self.img_label)

        # 文字标签
        self.name_label = QLabel(self.img_name)
        self.name_label.setAlignment(Qt.AlignCenter)
        self.name_label.setObjectName("hint")
        self.name_label.setTextFormat(Qt.PlainText)

        # 省略长文本
        font_metrics = self.name_label.fontMetrics()
        elided_text = font_metrics.elidedText(self.img_name, Qt.ElideMiddle, size)
        self.name_label.setText(elided_text)
        self.name_label.setToolTip(self.img_name)  # 悬停显示全名

        layout.addWidget(self.name_label)

    def _load_thumbnail(self, size: int):
        self.img_label.setText("…")
        load_thumbnail(self.image_path, self.image_path, size, self._show_thumbnail)

    def _show_thumbnail(self, path, image):
        if image.isNull():
            self.img_label.setText("无法读取")
        else:
            self._source = QPixmap.fromImage(image)
            self.resize_tile(self.img_label.width())

    def resize_tile(self, size):
        self.setFixedWidth(size + 10)
        self.img_label.setFixedSize(size, size)
        self.name_label.setText(
            self.name_label.fontMetrics().elidedText(
                self.img_name, Qt.ElideMiddle, size
            )
        )
        if self._source is not None:
            self.img_label.setPixmap(
                self._source.scaled(
                    size - 6, size - 6, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )

    def set_selected(self, selected: bool):
        role(self.img_label, "chosen" if selected else "tile")
        role(self.name_label, "chosenName" if selected else "hint")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.image_path)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            # 判断点击位置，如果是点文字则重命名，点图片则打开
            # 简化逻辑：点哪里双击都触发打开，重命名通过专门的动作或者名字双击（有点复杂，不如双击名字重命名）
            child = self.childAt(event.position().toPoint())
            if child == self.name_label and self.editable:
                self._start_rename()
            else:
                self.double_clicked.emit(self.image_path)

    def contextMenuEvent(self, event):
        """右键菜单"""
        if not self.editable:
            return
        menu = QMenu(self)
        menu.addAction(
            "打开文件位置",
            lambda: QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(Path(self.image_path).resolve().parent))
            ),
        )
        rename_action = menu.addAction("重命名")
        rename_action.triggered.connect(self._start_rename)

        delete_action = menu.addAction("从图库移除")
        delete_action.triggered.connect(lambda: self.delete_requested.emit(self.img_id))

        menu.addSeparator()

        open_action = menu.addAction("打开")
        open_action.triggered.connect(lambda: self.double_clicked.emit(self.image_path))

        menu.exec(QCursor.pos())

    def _start_rename(self):
        new_name, ok = QInputDialog.getText(
            self, "重命名", "输入新名称:", text=self.img_name
        )
        if ok and new_name and new_name != self.img_name:
            self.rename_requested.emit(self.img_id, self.img_name, new_name)
            self.img_name = new_name
            font_metrics = self.name_label.fontMetrics()
            elided_text = font_metrics.elidedText(
                self.img_name, Qt.ElideMiddle, self.img_label.width()
            )
            self.name_label.setText(elided_text)
            self.name_label.setToolTip(self.img_name)


class ImageLibraryPanel(QWidget):
    """图像库面板"""

    page_changed = Signal()
    selection_changed = Signal(list)
    reference_requested = Signal(str)
    batch_requested = Signal(list)
    search_requested = Signal(str)
    rebuild_requested = Signal()
    image_selected = Signal(str)  # 选中的图像路径
    import_requested = Signal(list, str)  # 请求导入图像列表(files, group)

    def __init__(
        self,
        image_db: Optional["ImageIndexDatabase"] = None,
        *,
        picker=False,
        multiple=True,
    ):
        super().__init__()
        self.image_db = image_db
        self.picker = picker
        self.multiple = multiple
        self.selected = {}
        self.page = 0
        self._thumbnails: List[ImageThumbnailWidget] = []
        self._setup_ui()

    def set_database(self, image_db: "ImageIndexDatabase"):
        """设置数据库实例"""
        self.image_db = image_db
        self.refresh()

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        self.tile_size = 144
        header = QHBoxLayout()
        heading = QLabel("选择素材" if self.picker else "图库")
        heading.setObjectName("heading")
        header.addWidget(heading)
        header.addStretch()
        density = QLabel("缩略图大小")
        density.setObjectName("hint")
        header.addWidget(density)
        self.density = QSlider(Qt.Horizontal)
        self.density.setRange(0, 3)
        self.density.setValue(1)
        self.density.setFixedWidth(96)
        self.density.setAccessibleName("缩略图大小")
        self.density.valueChanged.connect(self._resize_tiles)
        header.addWidget(self.density)
        layout.addLayout(header)

        # 搜索栏
        search_layout = QHBoxLayout()

        self.search_input = QLineEdit()
        self.search_input.returnPressed.connect(self._on_search)
        search_layout.addWidget(self.search_input, 1)
        self.filter_btn = LibraryFilterButton(self.search_input, self._on_search)
        search_layout.addWidget(self.filter_btn)
        self.search_btn = QPushButton("搜索")
        self.search_btn.setProperty("primary", True)
        self.search_btn.setProperty("glyph", "search")
        self.search_btn.clicked.connect(self._on_search)
        search_layout.addWidget(self.search_btn)
        layout.addLayout(search_layout)

        # 分组筛选
        tools = QHBoxLayout()
        self.group_combo = QComboBox()
        self.group_combo.setAccessibleName("搜索分组")
        self.group_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.group_combo.setMinimumContentsLength(4)
        self.group_combo.addItem("全部")
        self.group_combo.addItem("默认")
        self.group_combo.currentIndexChanged.connect(self._on_group_changed)
        self.group_combo.setContextMenuPolicy(Qt.CustomContextMenu)
        self.group_combo.customContextMenuRequested.connect(self._on_group_context_menu)
        tools.addWidget(self.group_combo, 1)

        # 新建分组
        self.new_group_btn = QPushButton()
        self.new_group_btn.setText("+")
        self.new_group_btn.setFixedSize(28, 28)
        self.new_group_btn.setToolTip("新建分组")
        # 使用样式表美化 "+" 号
        self.new_group_btn.setStyleSheet("padding: 0; font-size: 17px;")
        self.new_group_btn.clicked.connect(self._on_new_group)
        tools.addWidget(self.new_group_btn)

        self.import_btn = QPushButton("导入")
        self.import_btn.setProperty("glyph", "folder")
        self.import_btn.setToolTip("导入图片到库")
        self.import_btn.clicked.connect(self._on_import_btn_clicked)
        tools.addWidget(self.import_btn)

        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.setProperty("glyph", "refresh")
        self.refresh_btn.clicked.connect(self._on_search)
        tools.addWidget(self.refresh_btn)

        # 重建索引按钮
        self.rebuild_btn = QPushButton("重建索引")
        self.rebuild_btn.setToolTip("重建所有图片的语义索引（用于改进搜索）")
        if not models_enabled():
            self.rebuild_btn.setEnabled(False)
            self.rebuild_btn.setToolTip("本次启动已停用 AI 模型，请以常规模式重建索引")
        self.rebuild_btn.clicked.connect(self._on_rebuild_index)
        tools.addWidget(self.rebuild_btn)

        if self.picker:
            self.group_combo.setContextMenuPolicy(Qt.NoContextMenu)
            for button in (self.import_btn, self.new_group_btn, self.rebuild_btn):
                button.hide()
        self.previous = QPushButton("上一页")
        self.following = QPushButton("下一页")
        self.previous.clicked.connect(lambda: self._page(self.page - 1))
        self.following.clicked.connect(lambda: self._page(self.page + 1))
        for button in (self.previous, self.following):
            button.setEnabled(False)
            tools.addWidget(button)
        layout.addLayout(tools)

        # 状态标签
        count = 0
        if self.image_db:
            try:
                count = self.image_db.get_image_count()
            except Exception:
                pass
        self.status_label = ElidedLabel(f"图像库: {count} 张图片")
        self.status_label.setObjectName("hint")
        layout.addWidget(self.status_label)

        # 缩略图滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.thumbnail_widget = QWidget()
        self.thumbnail_layout = QGridLayout(self.thumbnail_widget)
        self.thumbnail_layout.setContentsMargins(5, 5, 5, 5)
        self.thumbnail_layout.setSpacing(5)
        self.thumbnail_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        scroll_area.setWidget(self.thumbnail_widget)
        self.scroll = scroll_area
        body = QHBoxLayout()
        self.empty = QLabel()
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setObjectName("empty")
        body.addWidget(self.empty, 1)
        body.addWidget(scroll_area, 1)
        self._empty_state()
        layout.addLayout(body, 1)
        if not self.picker:
            self.details = QWidget()
            self.details.setFixedWidth(226)
            info = QVBoxLayout(self.details)
            self.preview = LibraryPreview()
            info.setContentsMargins(10, 4, 10, 4)
            self.description = QPlainTextEdit()
            self.description.setAccessibleName("照片信息与路径")
            self.description.setReadOnly(True)
            self.description.setMinimumHeight(52)
            info.addWidget(self.preview, 2)
            info.addWidget(self.description, 1)
            body.addWidget(self.details)
            row = QHBoxLayout()
            self.count = QLabel("单击选择，双击打开")
            row.addWidget(self.count, 1)
            self.open_btn = QPushButton("打开编辑")
            self.open_btn.clicked.connect(
                lambda: self.image_selected.emit(next(iter(self.selected)))
            )
            self.reference_btn = QPushButton("用作参考图")
            self.reference_btn.clicked.connect(
                lambda: self.reference_requested.emit(next(iter(self.selected)))
            )
            self.batch_btn = QPushButton("批量导出…")
            self.batch_btn.clicked.connect(
                lambda: self.batch_requested.emit(list(self.selected))
            )
            self.remove_btn = QPushButton("从图库移除")
            self.remove_btn.clicked.connect(self.remove_selected)
            clear = QPushButton("清空选择")
            clear.clicked.connect(lambda: self.select({}))
            for btn in (
                self.open_btn,
                self.reference_btn,
                self.batch_btn,
                self.remove_btn,
                clear,
            ):
                row.addWidget(btn)
            layout.addLayout(row)
            self.select({})

    def refresh(self):
        """刷新图像列表"""
        # 更新分组
        current_group = self.group_combo.currentText()
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        self.group_combo.addItem("全部")
        if self.image_db:
            groups = self.image_db.get_groups()
            self.group_combo.addItems(groups)

        index = self.group_combo.findText(current_group)
        if index >= 0:
            self.group_combo.setCurrentIndex(index)
        else:
            self.group_combo.setCurrentIndex(0)
        self.group_combo.blockSignals(False)

        if self.search_input.text().strip() and self.isEnabled():
            self._on_search()
        else:
            self._load_images(self.group_combo.currentText())

    def _load_images(self, group: str):
        """加载特定分组图像"""
        self._clear_thumbnails()
        if not self.image_db:
            return

        self._page(0)

    def _page(self, page):
        self.page_changed.emit()
        self.page = max(0, page)
        rows = self.image_db.get_images_by_group(
            self.group_combo.currentText(), limit=51, offset=self.page * 50
        )
        self.show_search_results(rows[:50])
        self.previous.setEnabled(self.page > 0)
        self.following.setEnabled(len(rows) > 50)
        self.status_bar_update(len(self._thumbnails))
        self.status_label.setText(
            f"第 {self.page + 1} 页  ·  " + self.status_label.text()
        )

    def status_bar_update(self, count):
        try:
            if self.image_db is None:
                self.status_label.setText(f"当前显示: {count}")
                return
            total = self.image_db.get_image_count()
            self.status_label.setText(f"当前显示: {count} / 总计: {total}")
        except Exception:
            self.status_label.setText(f"当前显示: {count}")

    def _clear_thumbnails(self):
        """清除所有缩略图"""
        self._thumbnails.clear()

        # 清除布局中的所有项
        while self.thumbnail_layout.count():
            item = self.thumbnail_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def show_search_results(self, results: List[Dict[str, Any]]):
        """显示搜索结果"""
        self._clear_thumbnails()

        self.previous.setEnabled(False)
        self.following.setEnabled(False)
        self.scroll.verticalScrollBar().setValue(0)
        if not self.picker:
            self.select({})
        if not results:
            self._empty_state()
            self.status_label.setText("未找到匹配的图片")
            return

        thumb_size = self.tile_size
        for result in results:
            image_path = result.get("path", "")
            if not image_path or (self.picker and not Path(image_path).exists()):
                continue

            # 改用 ImageThumbnailWidget
            name = result.get("metadata", {}).get("name", Path(image_path).name)
            img_id = result.get("id")

            thumb = ImageThumbnailWidget(image_path, thumb_size, name, img_id)
            thumb.editable = not self.picker
            thumb.metadata = result.get("metadata", {})
            thumb.set_selected(image_path in self.selected)
            thumb.clicked.connect(self._on_thumbnail_clicked)
            thumb.double_clicked.connect(self._on_thumbnail_double_clicked)
            thumb.rename_requested.connect(self._on_rename_requested_from_thumb)
            thumb.delete_requested.connect(self._on_delete_requested_from_thumb)

            self._thumbnails.append(thumb)

            kind = result.get("match_type")
            if kind == "filter":
                detail = "画面筛选"
            elif kind == "name":
                detail = "名称或路径匹配"
            elif kind == "semantic":
                detail = f"语义匹配 · 余弦相似度 {result['semantic_similarity']:.3f}"
            else:
                detail = (
                    f"图像相似度 {result['similarity']:.3f}"
                    if "similarity" in result
                    else ""
                )
            thumb.setToolTip("\n".join(filter(None, (name, detail, image_path))))
        self._arrange_thumbnails()
        self._empty_state()
        visible = len(self._thumbnails)
        missing = len(results) - visible
        suffix = f"，另有 {missing} 个文件已移走或无法访问" if missing else ""
        self.status_label.setText(f"显示 {visible} 张匹配图片{suffix}")

    def _on_search(self):
        """执行搜索"""
        query = self.search_input.text().strip()
        if not query:
            # 空查询时刷新显示全部
            self.refresh()
            return

        if not self.image_db:
            self.status_label.setText("图像库未初始化")
            return

        self.search_requested.emit(query)

    def _on_thumbnail_clicked(self, image_path: str):
        thumb = next(t for t in self._thumbnails if t.image_path == image_path)
        chosen = self.selected.copy() if self.multiple else {}
        if image_path in self.selected:
            chosen.pop(image_path, None)
        else:
            chosen[image_path] = thumb.img_id
        self.select(chosen)

    def select(self, chosen):
        self.selected = chosen
        for thumb in self._thumbnails:
            thumb.set_selected(thumb.image_path in chosen)
        self.selection_changed.emit(list(chosen))
        if self.picker:
            return
        n = len(chosen)
        self.details.setVisible(bool(n))
        if n:
            path = next(reversed(chosen))
            thumb = next(t for t in self._thumbnails if t.image_path == path)
            meta = thumb.metadata
            self.description.setPlainText(
                f"{thumb.img_name}\n{meta.get('width', '?')} × {meta.get('height', '?')}"
                f"\nID {thumb.img_id}\n{path}"
            )
            self.preview.setText("加载中…")
            load_thumbnail(path, path, 720, self._preview_ready)
        self._arrange_thumbnails()
        self.count.setText(f"已选择 {n} 张" if n else "单击选择，双击打开")
        self.open_btn.setEnabled(n == 1)
        self.reference_btn.setEnabled(n == 1)
        self.batch_btn.setEnabled(bool(n))
        self.remove_btn.setEnabled(bool(n))

    def _preview_ready(self, path, image):
        if not self.selected or path != next(reversed(self.selected)):
            return
        if image.isNull():
            self.preview.setText("文件已移走或无法读取")
        else:
            self.preview.setPixmap(QPixmap.fromImage(image))

    def remove_selected(self):
        from PySide6.QtWidgets import QMessageBox

        if (
            not self.picker
            and self.selected
            and QMessageBox.question(
                self,
                "从图库移除",
                f"移除所选的 {len(self.selected)} 张图片？磁盘文件会保留。",
            )
            == QMessageBox.Yes
        ):
            for key in self.selected.values():
                self.image_db.remove_image(key)
            self.select({})
            self.refresh()

    def _on_rename_requested_from_thumb(self, img_id, old_name, new_name):
        """缩略图请求重命名"""
        if self.image_db:
            self.image_db.update_image_metadata(img_id, {"name": new_name})
            # 这里不需要刷新整个列表，因为widget自己已经更新了文字
            self.status_label.setText(f"已重命名: {old_name} -> {new_name}")

    def _on_delete_requested_from_thumb(self, img_id):
        """缩略图请求删除"""
        self.select(
            {t.image_path: img_id for t in self._thumbnails if t.img_id == img_id}
        )
        self.remove_selected()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Delete and not self.picker:
            self.remove_selected()
            return
        super().keyPressEvent(event)

    def _on_thumbnail_double_clicked(self, image_path: str):
        """缩略图双击"""
        if self.picker:
            thumb = next(t for t in self._thumbnails if t.image_path == image_path)
            self.select({**self.selected, image_path: thumb.img_id})
        self.image_selected.emit(image_path)

    def resizeEvent(self, event):
        """窗口大小改变"""
        super().resizeEvent(event)
        self._arrange_thumbnails()

    def _empty_state(self):
        self.empty.setVisible(not self._thumbnails)
        self.scroll.setVisible(bool(self._thumbnails))
        if self.search_input.text().strip():
            self.empty.setText("没有匹配的照片\n\n试试其他关键词，或减少筛选条件")
        elif self.picker:
            self.empty.setText("当前分组暂无照片\n\n可以从本地文件选择")
        else:
            self.empty.setText("当前分组暂无照片\n\n点击「导入」添加照片，或切换分组")

    def _resize_tiles(self, step):
        self.tile_size = 112 + step * 32
        for thumb in self._thumbnails:
            thumb.resize_tile(self.tile_size)
        self._arrange_thumbnails()

    def _arrange_thumbnails(self):
        if not self._thumbnails:
            return
        reserved = 236 if not self.picker and self.selected else 0
        cols = max(1, (self.width() - reserved - 62) // (self.tile_size + 15))
        if self.thumbnail_layout.count() and getattr(self, "_columns", None) == cols:
            return
        self._columns = cols
        while self.thumbnail_layout.count():
            self.thumbnail_layout.takeAt(0)
        for index, thumb in enumerate(self._thumbnails):
            self.thumbnail_layout.addWidget(thumb, *divmod(index, cols))

    def _on_group_changed(self, index):
        """分组改变"""
        # 防止递归刷新
        if self.group_combo.signalsBlocked():
            return
        self.group_combo.setToolTip(self.group_combo.currentText())
        self._on_search()

    def _on_new_group(self):
        """新建分组"""
        name, ok = QInputDialog.getText(self, "新建分组", "请输入分组名称:")
        if ok and name:
            # 添加到下拉框
            self.group_combo.blockSignals(True)
            if self.group_combo.findText(name) == -1:
                self.group_combo.addItem(name)
            self.group_combo.setCurrentText(name)
            self.group_combo.blockSignals(False)

            # 持久化保存分组到数据库
            if self.image_db:
                self.image_db.add_group(name)

            # 刷新显示
            self._load_images(name)

    def _on_group_context_menu(self, pos):
        """分组下拉框右键菜单"""
        current_group = self.group_combo.currentText()

        # 不允许删除 "全部" 和 "默认" 分组
        if current_group in ["全部", "默认"]:
            return

        menu = QMenu(self)

        delete_action = menu.addAction(f"删除分组 '{current_group}'")
        delete_action.triggered.connect(lambda: self._delete_group(current_group))

        rename_action = menu.addAction(f"重命名分组 '{current_group}'")
        rename_action.triggered.connect(lambda: self._rename_group(current_group))

        menu.exec_(self.group_combo.mapToGlobal(pos))

    def _delete_group(self, group_name: str):
        """删除分组"""
        from PySide6.QtWidgets import QMessageBox

        # 确认删除
        result = QMessageBox.question(
            self,
            "确认删除",
            f"确定要删除分组 '{group_name}' 吗？\n分组内的图片将移动到 '默认' 分组。",
            QMessageBox.Yes | QMessageBox.No,
        )

        if result != QMessageBox.Yes:
            return

        # 从数据库删除分组（移动图片到默认分组）
        if self.image_db:
            self.image_db.delete_group(group_name)

        # 从下拉框移除
        index = self.group_combo.findText(group_name)
        if index >= 0:
            self.group_combo.removeItem(index)

        # 切换到全部分组
        self.group_combo.setCurrentIndex(0)
        self.refresh()

        self.status_label.setText(f"已删除分组: {group_name}")

    def _rename_group(self, old_name: str):
        """重命名分组"""
        new_name, ok = QInputDialog.getText(
            self, "重命名分组", "请输入新名称:", text=old_name
        )
        if ok and new_name and new_name != old_name:
            # 更新数据库
            if self.image_db:
                self.image_db.rename_group(old_name, new_name)

            # 更新下拉框
            index = self.group_combo.findText(old_name)
            if index >= 0:
                self.group_combo.setItemText(index, new_name)

            self.refresh()
            self.status_label.setText(f"已重命名分组: {old_name} -> {new_name}")

    def _on_rebuild_index(self):
        """重建所有图片的语义索引"""
        from PySide6.QtWidgets import QMessageBox

        if not self.image_db:
            QMessageBox.warning(self, "错误", "图像库未初始化")
            return

        # 确认
        result = QMessageBox.question(
            self,
            "重建索引",
            "将使用AI模型重新分析所有图片，以提高语义搜索准确度。\n\n"
            "这个过程可能需要几分钟，是否继续？",
            QMessageBox.Yes | QMessageBox.No,
        )

        if result != QMessageBox.Yes:
            return

        self.rebuild_requested.emit()

    def _on_import_btn_clicked(self):
        """导入按钮点击"""
        # 使用统一的图像选择对话框
        from .image_picker_dialog import pick_images

        files = pick_images(self.image_db, multi_select=True, parent=self)

        if files:
            # 询问分组
            groups = [
                self.group_combo.itemText(i)
                for i in range(self.group_combo.count())
                if self.group_combo.itemText(i) != "全部"
            ]
            if not groups:
                groups = ["默认"]

            group, ok = QInputDialog.getItem(
                self, "选择分组", "请选择导入的分组:", groups, 0, True
            )
            if ok and group:
                self.import_requested.emit(files, group)
