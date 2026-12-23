"""A read-only report for the model files, runtime and optional camera probe."""

import shlex
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..core.model_status import ENCODERS, LABELS, OPTIONAL_PROBES
from ..utils.model_download import FILES

PROBE_LABELS = {"failed": "失败", "skipped": "已跳过", "fallback": "已回退"}


class ModelStatusDialog(QDialog):
    PROBE_ENCODERS = 2
    PROBE_OPTIONAL: ClassVar = {i + 3: key for i, key in enumerate(OPTIONAL_PROBES)}

    def __init__(self, result, parent=None, *, focus=None):
        super().__init__(parent)
        self.setWindowTitle("离线模型与设备")
        self.resize(790, 562)
        self.rows = result["models"]
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)
        runtime = result["torch_version"]
        enabled = result["models_enabled"]
        self._models_enabled = enabled
        device = result["preferred_device"].upper()
        label = f"Torch {runtime}" if runtime else "Torch 不可用"
        mode = "低内存模式" if result["low_memory"] else "标准模式"
        title = QLabel(f"首选设备  {device}    ·    {label}    ·    {mode}")
        title.setObjectName("heading")
        root.addWidget(title)
        hint = QLabel(
            "文件检查只读取下方目录。实测使用合成图或固定短语，耗时包含加载。缺少权重时仍可使用手绘选区、GrabCut 和基础调色。"
        )
        if not enabled:
            title.setText(f"AI 模型已停用    ·    {mode}")
            hint.setText(
                "当前仅核对本地文件。可使用规则调色、画面筛选和 GrabCut。"
                "如需实测，请移除 --no-ai 和 AIP_NO_AI 后重启。"
            )
        if result["low_memory"]:
            title.setText(
                title.text()
                + f"    ·    OpenCV {max(1, result['opencv_threads'])} 线程"
            )
        hint.setWordWrap(True)
        root.addWidget(hint)
        path = QHBoxLayout()
        path.addWidget(QLabel("模型目录"))
        self.folder = QLineEdit(result["models_dir"])
        self.folder.setReadOnly(True)
        self.folder.setCursorPosition(0)
        self.folder.setToolTip(self.folder.text())
        path.addWidget(self.folder, 1)
        self.open_btn = QPushButton("打开目录")
        self.open_btn.setEnabled(Path(self.folder.text()).is_dir())
        self.open_btn.clicked.connect(self._open)
        path.addWidget(self.open_btn)
        root.addLayout(path)
        self.table = QTableWidget(len(self.rows), 4)
        self.table.setAccessibleName("本地模型与推理状态")
        self.table.setHorizontalHeaderLabels(["模型", "用途", "文件检查", "实际推理"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        for index, row in enumerate(self.rows):
            trial = row.get("probe")
            state = (
                "未实测" if row["key"] in (*FILES, *ENCODERS, *OPTIONAL_PROBES) else "—"
            )
            if trial:
                state = PROBE_LABELS.get(trial["state"], trial["detail"])
            values = [row["name"], row["purpose"], LABELS[row["state"]], state]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.table.setItem(index, col, item)
        root.addWidget(self.table, 1)
        self.details = QLabel()
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        self.details.setMinimumHeight(46)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        root.addWidget(self.details)
        actions = QHBoxLayout()
        self.copy_btn = QPushButton("复制所选模型的安装命令")
        self.copy_btn.clicked.connect(self._copy)
        actions.addWidget(self.copy_btn)
        actions.addStretch()
        self.optional_btn = QPushButton()
        self.optional_btn.hide()
        self.optional_btn.clicked.connect(self._optional_probe)
        actions.addWidget(self.optional_btn)
        self.encoder_btn = QPushButton("实测搜图与调色")
        self.encoder_btn.setToolTip(
            "用红蓝两幅合成图与固定短语验证中英文检索和调色语义"
        )
        self.encoder_btn.setEnabled(
            enabled
            and any(
                row["key"] in ("clip", "minilm") and row["state"] == "verified"
                for row in self.rows
            )
        )
        self.encoder_btn.clicked.connect(lambda: self.done(self.PROBE_ENCODERS))
        actions.addWidget(self.encoder_btn)
        self.test_btn = QPushButton("实测相机模型")
        self.test_btn.setToolTip("只实测校验通过的相机权重，使用内置合成图，全程离线")
        self.test_btn.setEnabled(
            enabled
            and any(
                row["key"] in FILES and row["state"] == "verified" for row in self.rows
            )
        )
        self.test_btn.setProperty("primary", True)
        self.test_btn.clicked.connect(self.accept)
        actions.addWidget(self.test_btn)
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        actions.addWidget(close)
        root.addLayout(actions)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.table.currentCellChanged.connect(self._describe)
        selected = next((i for i, r in enumerate(self.rows) if r["key"] == focus), 0)
        self.table.setCurrentCell(selected, 0)

    def _optional_probe(self):
        key = self.rows[self.table.currentRow()]["key"]
        for code, name in self.PROBE_OPTIONAL.items():
            if name == key:
                self.done(code)
                return

    def _describe(self):
        row = self.rows[self.table.currentRow()]
        self.optional_btn.setVisible(row["key"] in OPTIONAL_PROBES)
        self.optional_btn.setText(f"实测 {row['name']}")
        self.optional_btn.setEnabled(
            self._models_enabled and row["state"] == "verified"
        )
        self.optional_btn.setToolTip(
            "用两条固定描述检查冷暖方向，约需数 GB 内存，不会打开照片或下载文件"
            if row["key"] == "qwen"
            else "使用合成图验证 SAM 2，不会自动下载"
        )
        detail = row["detail"]
        if row["missing_packages"]:
            detail += "。缺少依赖 " + ", ".join(row["missing_packages"])
        if "probe" in row:
            trial = row["probe"]
            detail += "\n实测  " + trial["detail"]
            if "dimensions" in trial:
                detail += f" · {trial['dimensions']} 维 · 样本匹配 {trial['correct']}/2"
            if "circle_iou" in trial:
                detail += f" · 交并比 {trial['circle_iou']:.4f}"
            if "warm" in trial:
                if "dtype" in trial:
                    detail += f" · {trial['dtype']}"
                detail += f" · 暖色温 {trial['warm']:+g} · 冷色温 {trial['cool']:+g}"
        self.details.setText(detail)
        self.copy_btn.setText("复制所选模型的安装命令")
        keys = "clip multilingual" if row["key"] == "multilingual" else row["key"]
        root = Path(__file__).resolve().parents[2]
        launcher = root / "launch.py"
        if launcher.is_file() and (root / "runtime").is_dir():
            python = (
                root
                / "runtime"
                / ("python.exe" if sys.platform == "win32" else "bin/python3")
            )
            args = [
                str(python),
                "-I",
                "-B",
                str(launcher),
                "--models",
                "--only",
                *keys.split(),
            ]
            self.command = (
                subprocess.list2cmdline(args)
                if sys.platform == "win32"
                else shlex.join(args)
            )
        else:
            self.command = f"python -m src.models --only {keys}"
        self.copy_btn.setToolTip(self.command)

    def _copy(self):
        QApplication.clipboard().setText(self.command)
        self.copy_btn.setText("已复制，尚未下载")

    def _open(self):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder.text())):
            self.details.setText("无法打开模型目录，请检查访问权限。")
