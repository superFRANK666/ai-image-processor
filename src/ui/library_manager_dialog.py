"""
图像库管理对话框
用于管理、浏览、删除和导入图像库资源
"""
from __future__ import annotations
import os
from pathlib import Path

# 导入中文路径安全的图像IO函数 (使用相对导入)

from .thumbnails import load_thumbnail
from .library_search import LibrarySearch
from .library_filters import LibraryFilterButton
from PySide6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QListWidget, QListWidgetItem, QLineEdit,
    QMessageBox, QSplitter, QGroupBox, QFormLayout,
    QMenu
)
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QIcon, QPixmap

# 使用相对导入项目模块
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..ai import ImageIndexDatabase
from .image_picker_dialog import pick_images

class LibraryManagerDialog(QDialog):
    """图像库管理器"""
    
    import_requested = Signal(list)  # 请求导入
    delete_requested = Signal(str)   # 请求删除
    
    def __init__(self, image_db: ImageIndexDatabase, parent=None):
        super().__init__(parent)
        self.image_db = image_db
        self.search = LibrarySearch(self)
        self.search.completed.connect(self._show_images)
        self.search.failed.connect(self._search_error)
        self.setWindowTitle("图像库管理")
        self.resize(1000, 700)
        
        self.current_page = 0
        self.page_size = 50
        
        self._setup_ui()
        self.refresh_library()
        
    def _setup_ui(self):
        """设置UI布局"""
        layout = QVBoxLayout(self)
        
        # 1. 顶部工具栏
        toolbar = QHBoxLayout()
        
        self.btn_import = QPushButton("导入图片")
        self.btn_import.setIcon(QIcon.fromTheme("document-new"))
        self.btn_import.clicked.connect(self._on_import_clicked)
        toolbar.addWidget(self.btn_import)
        
        self.btn_delete = QPushButton("删除选中")
        self.btn_delete.setIcon(QIcon.fromTheme("edit-delete"))
        self.btn_delete.clicked.connect(self._on_delete_clicked)
        toolbar.addWidget(self.btn_delete)
        
        self.btn_refresh = QPushButton("刷新")
        self.btn_refresh.setIcon(QIcon.fromTheme("view-refresh"))
        self.btn_refresh.clicked.connect(self.refresh_library)
        toolbar.addWidget(self.btn_refresh)
        
        toolbar.addStretch()
        
        self.search_input = QLineEdit()
        self.search_input.setMinimumWidth(145)
        self.search_input.setMaximumWidth(250)
        self.search_input.returnPressed.connect(self._on_search)
        toolbar.addWidget(self.search_input)
        self.filter_btn = LibraryFilterButton(self.search_input, self._on_search)
        toolbar.addWidget(self.filter_btn)
        
        self.btn_search = QPushButton("搜索")
        self.btn_search.clicked.connect(self._on_search)
        toolbar.addWidget(self.btn_search)
        
        layout.addLayout(toolbar)
        
        # 2. 主要内容区 (Splitter: 列表 | 详情)
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧列表
        list_container = QWidget()
        list_layout = QVBoxLayout(list_container)
        list_layout.setContentsMargins(0,0,0,0)
        
        self.list_widget = QListWidget()
        self.list_widget.setIconSize(QSize(120, 120))
        self.list_widget.setViewMode(QListWidget.IconMode)
        self.list_widget.setResizeMode(QListWidget.Adjust)
        self.list_widget.setSpacing(10)
        self.list_widget.setSelectionMode(QListWidget.ExtendedSelection)
        self.list_widget.itemSelectionChanged.connect(self._on_selection_changed)
        self.list_widget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._show_context_menu)
        list_layout.addWidget(self.list_widget)
        
        # 分页控件
        pagination_layout = QHBoxLayout()
        self.btn_prev = QPushButton("上一页")
        self.btn_prev.clicked.connect(self._prev_page)
        self.btn_next = QPushButton("下一页")
        self.btn_next.clicked.connect(self._next_page)
        self.lbl_page = QLabel("第 1 页")
        
        pagination_layout.addWidget(self.btn_prev)
        pagination_layout.addWidget(self.lbl_page)
        pagination_layout.addWidget(self.btn_next)
        pagination_layout.addStretch()
        list_layout.addLayout(pagination_layout)
        
        splitter.addWidget(list_container)
        
        # 右侧详情
        self.detail_panel = QGroupBox("图片详情")
        self.detail_panel.setFixedWidth(300)
        detail_layout = QVBoxLayout(self.detail_panel)
        
        self.img_preview = QLabel("无预览")
        self.img_preview.setAlignment(Qt.AlignCenter)
        self.img_preview.setMinimumHeight(200)
        self.img_preview.setStyleSheet("background: #2d2d2d; border: 1px solid #444;")
        detail_layout.addWidget(self.img_preview)
        
        form_layout = QFormLayout()
        self.lbl_filename = QLabel("-")
        self.lbl_resolution = QLabel("-")
        self.lbl_path = QLabel("-")
        self.lbl_path.setWordWrap(True)
        self.lbl_id = QLabel("-")
        
        form_layout.addRow("文件名:", self.lbl_filename)
        form_layout.addRow("分辨率:", self.lbl_resolution)
        form_layout.addRow("ID:", self.lbl_id)
        form_layout.addRow("路径:", self.lbl_path)
        
        detail_layout.addLayout(form_layout)
        detail_layout.addStretch()
        
        splitter.addWidget(self.detail_panel)
        splitter.setSizes([700, 300]) # 默认比例
        
        layout.addWidget(splitter)
        
        # 3. 状态栏
        self.status_bar = QLabel("就绪")
        layout.addWidget(self.status_bar)
        
    def refresh_library(self):
        """刷新列表"""
        self._load_page(self.current_page)
        
    def _load_page(self, page_index: int):
        """加载指定页"""
        if not self.image_db:
            return
            
        self.list_widget.clear()
        self.lbl_filename.setText("-")
        self.img_preview.setText("无预览")
        
        offset = page_index * self.page_size
        
        self.search.cancel()
        query = self.search_input.text().strip()
        if query:
            self.current_page = 0
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            self.lbl_page.setText("搜索结果")
            self.status_bar.setText("搜索中…")
            self.search.start(self.image_db, query, 100)
            return
        else:
            total_count = self.image_db.get_image_count()
            images = self.image_db.get_all_images(limit=self.page_size, offset=offset)
            # 更新分页按钮状态
            self.btn_prev.setEnabled(page_index > 0)
            self.btn_next.setEnabled((offset + self.page_size) < total_count)
            self.lbl_page.setText(f"第 {page_index + 1} 页 (共 {total_count} 张)")
            
        self._show_images(images)

    def _show_images(self, images):
        self.images_data = images
        # 填充列表项
        for img in self.images_data:
            item = QListWidgetItem()
            path = img['path']
            name = Path(path).name
            item.setText(name)
            item.setData(Qt.UserRole, img) # 存储完整数据
            item.setToolTip(path)
            self.list_widget.addItem(item)
            
        for img in self.images_data:
            load_thumbnail(img["id"], img["path"], 120, self._update_item_icon)

        self.status_bar.setText(f"已加载 {len(self.images_data)} 张图片")
        
    def _update_item_icon(self, img_id, icon):
        """更新列表项图标"""
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            data = item.data(Qt.UserRole)
            if data['id'] == img_id:
                item.setIcon(QIcon(QPixmap.fromImage(icon)))
                break
                
    def _prev_page(self):
        if self.current_page > 0:
            self.current_page -= 1
            self.refresh_library()
            
    def _next_page(self):
        self.current_page += 1
        self.refresh_library()
        
    def _search_error(self, error):
        self.status_bar.setText(f"搜索失败：{error}")

    def _on_search(self):
        self.current_page = 0
        self.refresh_library()
        
    def _on_selection_changed(self):
        """选中项改变"""
        items = self.list_widget.selectedItems()
        if not items:
            return
            
        # 显示第一个选中项的详情
        item = items[0]
        data = item.data(Qt.UserRole)
        path = data['path']
        
        self.lbl_filename.setText(Path(path).name)
        self.lbl_id.setText(str(data['id'])[:8] + "...")
        self.lbl_path.setText(path)
        
        metadata = data.get("metadata", {})
        self.lbl_resolution.setText(f"{metadata.get('width', '?')} × {metadata.get('height', '?')}")
        self.img_preview.setText("加载中…")
        load_thumbnail(data["id"], path, 720, self._show_preview)

    def _show_preview(self, key, image):
        items = self.list_widget.selectedItems()
        if not items or items[0].data(Qt.UserRole)["id"] != key:
            return
        if image.isNull():
            self.img_preview.setText("加载失败")
        else:
            self.img_preview.setPixmap(QPixmap.fromImage(image).scaled(
                self.img_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _on_import_clicked(self):
        """导入图片"""
        # 使用统一的图像选择对话框
        files = pick_images(self.image_db, multi_select=True, parent=self)

        if files:
            self.accept()
            self.import_requested.emit(files)

    def _on_delete_clicked(self):
        """删除选中"""
        items = self.list_widget.selectedItems()
        if not items:
            return
            
        if QMessageBox.question(self, "确认删除", f"确定要从库中删除选中的 {len(items)} 张图片吗？") != QMessageBox.Yes:
            return
            
        ids_to_remove = []
        for item in items:
            data = item.data(Qt.UserRole)
            img_id = data['id']
            # 从数据库删除
            self.image_db.remove_image(img_id)
            ids_to_remove.append(img_id)
            
        # 刷新页面
        self.refresh_library()
        QMessageBox.information(self, "完成", "删除成功")

    def _show_context_menu(self, pos):
        """右键菜单"""
        item = self.list_widget.itemAt(pos)
        if not item:
            return
            
        menu = QMenu()
        act_open = menu.addAction("打开文件位置")
        act_delete = menu.addAction("从库中删除")
        
        action = menu.exec_(self.list_widget.mapToGlobal(pos))
        
        if action == act_open:
            data = item.data(Qt.UserRole)
            self._open_file_in_explorer(data['path'])
        elif action == act_delete:
            self._on_delete_clicked()
            
    def _open_file_in_explorer(self, path):
        import platform, subprocess
        path = str(Path(path).parent)
        if platform.system() == "Windows":
            os.startfile(path)
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
