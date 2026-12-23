"""Lightweight queue model and a single worker per batch dialog."""

from typing import ClassVar

from PySide6.QtCore import QAbstractTableModel, Qt, QThread, Signal
from PySide6.QtGui import QColor

from ..core.batch import export_images, gather_sources, preview
from ..core.runtime import low_memory
from .style_sheet import colors


class BatchWorker(QThread):
    processing = Signal(object)
    completed = Signal(object)

    def __init__(self, kind, paths, options=None):
        super().__init__()
        self.kind = kind
        self.paths = paths
        self.options = options
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            if self.kind == "preview":
                self.result = preview(
                    self.paths[0], self.options, 384 if low_memory() else 640
                )
            elif self.kind == "collect":
                self.result = gather_sources(
                    self.paths, cancelled=self.isInterruptionRequested
                )
            elif self.kind == "export":
                for item in export_images(
                    self.paths,
                    self.options,
                    cancelled=self.isInterruptionRequested,
                    started=self.processing.emit,
                ):
                    self.completed.emit(item)
        except Exception as exc:  # noqa: BLE001 - propagate worker errors to the Qt event loop
            self.error = str(exc) or type(exc).__name__
        finally:
            self.cancelled = self.isInterruptionRequested()


class BatchQueue(QAbstractTableModel):
    """Retain only names and small result records, even for very large queues."""

    STATES: ClassVar[dict] = {
        "waiting": ("待处理", "muted"),
        "active": ("处理中", "accent"),
        "saved": ("已导出", "good"),
        "failed": ("失败", "bad"),
        "skipped": ("已跳过", "warn"),
    }

    def __init__(self, parent):
        super().__init__(parent)
        self.paths = []
        self.rows = {}
        self.results = {}
        self.active = None

    def set_paths(self, paths):
        self.beginResetModel()
        self.paths = list(dict.fromkeys(paths))
        self.rows = {path: i for i, path in enumerate(self.paths)}
        self.results = {k: v for k, v in self.results.items() if k in self.rows}
        self.endResetModel()

    def unfinished(self):
        return [
            p
            for p in self.paths
            if p not in self.results or self.results[p].status == "failed"
        ]

    def prepare(self, paths):
        for path in paths:
            self.results.pop(path, None)
        if self.paths:
            self.dataChanged.emit(self.index(0, 1), self.index(len(self.paths) - 1, 2))

    def _refresh(self, path):
        if path is not None:
            i = self.rows[path]
            self.dataChanged.emit(self.index(i, 1), self.index(i, 2))

    def processing(self, path):
        previous, self.active = self.active, path
        self._refresh(previous)
        self._refresh(path)

    def record(self, item):
        self.results[item.source] = item
        self.active = None
        self._refresh(item.source)

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.paths)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else 3

    def headerData(self, section, orientation, role):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return ("照片", "状态", "输出 / 原因")[section]
        return None

    def data(self, index, role):
        if not index.isValid():
            return None
        path = self.paths[index.row()]
        item = self.results.get(path)
        status = "active" if path == self.active else item.status if item else "waiting"
        title, color = self.STATES[status]
        if role == Qt.ForegroundRole and index.column() == 1:
            return QColor(colors(self.parent())[color])
        if role == Qt.ToolTipRole:
            return (
                str(item.target or item.message)
                if item and index.column() == 2
                else str(path)
            )
        if role == Qt.DisplayRole:
            if index.column() == 0:
                return path.name
            if index.column() == 1:
                return title
            if item:
                return item.target.name if item.target else item.message
        return None
