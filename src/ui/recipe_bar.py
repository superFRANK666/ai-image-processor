"""Shared preset choices and user-controlled recipe files."""

import os
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, QStandardPaths, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from ..ai import ColorGradingParams
from ..core.config import COLOR_PRESETS, DATA_DIR
from ..core.recipes import RecipeStore, encode_recipe, read_recipe, validate_params
from .ui_utils import WheelBlocker


def add_recipes(combo, saved):
    combo.insertSeparator(combo.count())
    for name, values in COLOR_PRESETS.items():
        params = validate_params(ColorGradingParams(**values).to_dict())
        combo.addItem(name, params)
    if saved:
        combo.insertSeparator(combo.count())
        for name, params in saved.items():
            combo.addItem(f"我的 · {name}", params)


class RecipeBar(QWidget):
    applied = Signal(object)
    message = Signal(str)

    def __init__(self, get_params, store=None):
        super().__init__()
        self.get_params = get_params
        root = (
            DATA_DIR
            if os.environ.get("AIP_HOME", "").strip()
            else Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation))
        )
        self.store = store or RecipeStore(root / "recipes")
        self.combo = QComboBox()
        self.combo.setAccessibleName("选择配方")
        self.combo.setMinimumContentsLength(7)
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._blocker = WheelBlocker(self)
        self.combo.installEventFilter(self._blocker)
        self.combo.activated.connect(self._apply)
        save = QPushButton("保存配方")
        save.clicked.connect(self._save)
        manage = QPushButton("管理")
        self.menu = QMenu(manage)
        self.menu.addAction("导入并应用配方…", self._import)
        self.menu.addAction("导出当前参数…", self._export)
        self.menu.addAction("删除已存配方…", self._delete)
        manage.setMenu(self.menu)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.combo)
        layout.addWidget(save)
        layout.addWidget(manage)
        self.reload()

    def reload(self):
        self.combo.clear()
        self.combo.addItem("选择配方…")
        add_recipes(self.combo, self.store.load())

    def _apply(self, index):
        params = self.combo.itemData(index)
        self.combo.setCurrentIndex(0)
        if params is not None:
            self.applied.emit(params)

    def _save(self):
        self._save_as("", self.get_params())

    def _save_as(self, label, params):
        while True:
            label, ok = QInputDialog.getText(self, "保存配方", "配方名", text=label)
            if not ok:
                return False
            try:
                self.store.save(label, params)
            except FileExistsError:
                QMessageBox.information(
                    self, "名称已使用", "已有同名配方，请换个名字。"
                )
                continue
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "保存配方失败", str(exc))
                return False
            self.reload()
            self.message.emit("配方已保存，可在批量导出时使用")
            return True

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入配方", "", "调色配方 (*.json)")
        if not path:
            return
        try:
            name, params = read_recipe(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        if self._save_as(name, params):
            self.applied.emit(params)

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "导出当前参数", "调色配方.json", "调色配方 (*.json)"
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != ".json":
            target = Path(path + ".json")
            if (
                target.exists()
                and QMessageBox.question(
                    self, "覆盖文件", "此配方文件已存在，是否替换？"
                )
                != QMessageBox.Yes
            ):
                return
        try:
            payload = encode_recipe(target.stem, self.get_params())
            file = QSaveFile(str(target))
            if (
                not file.open(QIODevice.WriteOnly)
                or file.write(payload) != len(payload)
                or not file.commit()
            ):
                raise OSError(file.errorString())
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        self.message.emit("已导出 JSON 配方，不包含原图")

    def _delete(self):
        saved = self.store.load()
        if not saved:
            QMessageBox.information(self, "删除配方", "还没有保存的配方。")
            return
        name, ok = QInputDialog.getItem(
            self, "删除配方", "选择要删除的配方", list(saved), 0, False
        )
        if (
            not ok
            or QMessageBox.question(
                self,
                "确认删除",
                "确定删除所选配方吗？此操作不能撤销。",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            != QMessageBox.Yes
        ):
            return
        try:
            self.store.delete(name)
            self.reload()
            self.message.emit("配方已删除，当前照片的效果保持不变")
        except OSError as exc:
            QMessageBox.warning(self, "删除失败", str(exc))
