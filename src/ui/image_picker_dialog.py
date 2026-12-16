"""A selection dialog around the same paged browser used by the library."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from .image_library_panel import ImageLibraryPanel
from .library_search import LibrarySearch

if TYPE_CHECKING:
    from ..ai import ImageIndexDatabase


class ImagePickerDialog(QDialog):
    def __init__(self, image_db=None, multi_select=True, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择图片")
        self.resize(900, 600)
        self.multi_select = multi_select
        layout = QVBoxLayout(self)
        browse = QPushButton("浏览本地文件…")
        browse.clicked.connect(self._on_browse_files)
        layout.addWidget(browse)
        self.browser = browser = ImageLibraryPanel(
            image_db, picker=True, multiple=multi_select
        )
        layout.addWidget(browser, 1)
        self.search = LibrarySearch(self)
        self.search.completed.connect(browser.show_search_results)
        self.search.failed.connect(browser.status_label.setText)
        browser.page_changed.connect(self.search.cancel)
        browser.search_requested.connect(
            lambda query: self.search.start(
                image_db, query, 50, browser.group_combo.currentText()
            )
        )
        browser.image_selected.connect(lambda path: self.accept())
        browser.selection_changed.connect(self._selection)
        row = QHBoxLayout()
        self.summary = QLabel()
        self.summary.setMinimumWidth(60)
        self.summary.setWordWrap(True)
        row.addWidget(self.summary, 1)
        clear = QPushButton("清空选择")
        clear.clicked.connect(lambda: browser.select({}))
        self.confirm = QPushButton("确定")
        self.confirm.setAutoDefault(False)
        self.confirm.clicked.connect(self.accept)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        for button in (clear, self.confirm, cancel):
            row.addWidget(button)
        layout.addLayout(row)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self._selection([])
        if image_db is not None:
            browser.refresh()
        else:
            browser.setEnabled(False)
            browser.status_label.setText("图库尚未就绪，可直接选择本地文件")

    def _selection(self, paths):
        self.confirm.setEnabled(bool(paths))
        names = "、".join(Path(path).name for path in paths)
        self.summary.setText(f"已选 {len(paths)} 张  {names[:45]}")
        self.summary.setToolTip(names)

    def _on_browse_files(self):
        """浏览文件系统"""
        try:
            from ..core.config import SUPPORTED_FORMATS

            formats = " ".join([f"*{fmt}" for fmt in SUPPORTED_FORMATS])
        except ImportError:
            formats = "*.jpg *.png *.jpeg *.bmp *.tiff"

        if self.multi_select:
            files, _ = QFileDialog.getOpenFileNames(
                self, "选择图片", "", f"图像文件 ({formats});;所有文件 (*.*)"
            )
            if files:
                self.browser.select(dict.fromkeys(files))
        else:
            file, _ = QFileDialog.getOpenFileName(
                self, "选择图片", "", f"图像文件 ({formats});;所有文件 (*.*)"
            )
            if file:
                self.browser.select({file: None})

    def get_selected_paths(self) -> List[str]:
        """获取选中的路径"""
        return list(self.browser.selected)


def pick_images(
    image_db: Optional["ImageIndexDatabase"] = None,
    multi_select: bool = True,
    parent=None,
) -> Optional[List[str]]:
    """
    便捷函数：打开图像选择对话框

    Args:
        image_db: 图像数据库实例
        multi_select: 是否多选
        parent: 父窗口

    Returns:
        选中的文件路径列表，如果取消则返回None
    """
    dialog = ImagePickerDialog(image_db, multi_select, parent)
    try:
        if dialog.exec() == QDialog.Accepted:
            return dialog.get_selected_paths() or None
    finally:
        dialog.deleteLater()
    return None
