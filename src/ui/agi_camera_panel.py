"""
AGI相机面板
3D生成和动画预览
支持物体选择
"""

from __future__ import annotations

from pathlib import Path

# 使用相对导入
from typing import TYPE_CHECKING, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QElapsedTimer, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from ..ai import Mesh3D
from ..core.runtime import models_enabled
from .image_picker_dialog import pick_images
from .selection_canvas import SelectionCanvas
from .style_sheet import role
from .ui_utils import WheelBlocker
from .ui_utils import display_image as to_qimage
from .visuals import draw_studio, motion


class AnimationPreview(QLabel):
    """Play or scrub the rendered frames while keeping the originals intact."""

    frame_changed = Signal(int)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(280, 350)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setObjectName("preview")
        self._frames = []
        self._current_frame = 0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._next_frame)
        self._clock = QElapsedTimer()
        self.busy = False
        self.spin = QTimer(self)
        self.spin.setInterval(48)
        self.spin.timeout.connect(self.update)
        self.elapsed = QElapsedTimer()
        self.set_frames([])

    def set_busy(self, busy):
        self.busy = busy
        if busy:
            self.elapsed.start()
        self._sync_motion()
        self.update()

    def _sync_motion(self):
        if self.busy and self.isVisible() and motion(self) and not self._frames:
            self.spin.start()
        else:
            self.spin.stop()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_motion()

    def hideEvent(self, event):
        self.spin.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        if self._frames:
            return super().paintEvent(event)
        delta = self.elapsed.elapsed() / 850 if self.spin.isActive() else 0
        draw_studio(self, 0.68 + delta, self.busy)

    def sizeHint(self):
        # Let the scroll area follow the viewport height, not the last pixmap.
        return self.minimumSize()

    def minimumSizeHint(self):
        return self.minimumSize()

    @property
    def index(self):
        return self._current_frame

    @property
    def current_frame(self):
        return self._frames[self.index] if self._frames else None

    def set_frames(self, frames):
        self.pause()
        self._frames = frames
        self._sync_motion()
        self._current_frame = 0
        if frames:
            self.seek(0)
        else:
            self.setText("生成模型或动画后在这里预览")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._show_frame()

    def _show_frame(self):
        if not self._frames:
            return
        frame = self._frames[self.index]
        h, w = frame.shape[:2]
        scale = min(max(1, self.width() - 10) / w, max(1, self.height() - 10) / h)
        size = max(1, round(w * scale)), max(1, round(h * scale))
        preview = cv2.resize(
            frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        )
        self.setPixmap(QPixmap.fromImage(to_qimage(preview)))

    def seek(self, index):
        if 0 <= index < len(self._frames):
            self._current_frame = index
            self._show_frame()
            self.frame_changed.emit(index)

    def _next_frame(self):
        if self._frames:
            elapsed = round(self._clock.elapsed() * self._fps / 1000)
            self.seek((self._start_frame + elapsed) % len(self._frames))

    def play(self, fps=30):
        if len(self._frames) > 1:
            self._fps = fps
            self._start_frame = self.index
            self._clock.start()
            self._timer.start(max(1, round(1000 / fps)))

    def pause(self):
        self._timer.stop()

    def stop(self):
        self.pause()
        self.seek(0)

    def is_playing(self):
        return self._timer.isActive()

    def set_frame_rate(self, fps):
        if self.is_playing():
            self.play(fps)


class AGICameraPanel(QWidget):
    """AGI相机面板"""

    generate_3d_requested = Signal(dict)  # 参数字典
    generate_animation_requested = Signal(dict)
    object_selected = Signal(int, int)  # 点选物体
    object_box_selected = Signal(int, int, int, int)  # 框选物体
    object_path_selected = Signal(list)  # 划线选择物体 (路径点列表)
    candidate_requested = Signal(int)
    cutout_requested = Signal()
    import_mask_requested = Signal()
    alpha_requested = Signal()
    pixels_changed = Signal()
    selection_cleared = Signal()
    selection_changed = Signal()
    generate_object_3d_requested = Signal(dict)  # 从选中物体生成3D
    generate_multiview_3d_requested = Signal(dict)  # 多视角3D重建
    export_animation_requested = Signal(object, str, int)
    export_3d_model_requested = Signal()  # 导出3D模型
    export_rotation_requested = Signal(object)

    def __init__(self):
        super().__init__()
        self._mesh: Optional[Mesh3D] = None
        self._frames: List[np.ndarray] = []
        self._wheel_blocker = WheelBlocker(self)
        self._has_selection = False
        self.preserve_mask = False
        self._document_image = None
        self._multiview_images: List[str] = []  # 多视角图片路径列表
        self.image_db = None  # 图像数据库引用
        self._setup_ui()
        self._connect_signals()
        self.set_animation([])

    def set_database(self, image_db):
        """设置图像数据库"""
        self.image_db = image_db

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # 物体选择区域
        self.subject = selection_group = QGroupBox("选择主体")
        selection_group.setObjectName("subject")
        selection_group.setStyleSheet("QPushButton {padding: 6px 9px;}")
        selection_layout = QVBoxLayout(selection_group)

        # 选择模式 - 放在图像上方
        mode_layout = QHBoxLayout()
        self.segment_backend = QComboBox(self)
        self.segment_backend.hide()
        self.segment_backend.setAccessibleName("主体分割方式")
        self.segment_backend.addItem("自动", "mobile-sam")
        self.segment_backend.addItem("SAM 2", "sam2")
        self.segment_backend.addItem("传统", "grabcut")
        self.segment_backend.setToolTip(
            "自动优先使用 MobileSAM，缺少模型时改用传统分割。\n"
            "SAM 2 需单独安装，可从「帮助 → 离线模型与设备」检查。\n"
            "传统模式使用 GrabCut 或手绘多边形。切换方式将在下次选取时生效。"
        )
        self.segment_backend.installEventFilter(self._wheel_blocker)
        if not models_enabled():
            self.segment_backend.setCurrentIndex(
                self.segment_backend.findData("grabcut")
            )
            self.segment_backend.setEnabled(False)
            self.segment_backend.setToolTip("本次启动已停用 AI 模型")

        self.point_mode_btn = QPushButton("点选")
        self.point_mode_btn.setCheckable(True)
        self.point_mode_btn.setChecked(True)
        self.point_mode_btn.setMinimumWidth(50)
        mode_layout.addWidget(self.point_mode_btn)

        self.box_mode_btn = QPushButton("框选")
        self.box_mode_btn.setToolTip("适合复杂主体，请在边缘之外留出少量背景")
        self.box_mode_btn.setCheckable(True)
        self.box_mode_btn.setMinimumWidth(50)
        mode_layout.addWidget(self.box_mode_btn)

        self.path_mode_btn = QPushButton("划线")
        self.path_mode_btn.setCheckable(True)
        self.path_mode_btn.setMinimumWidth(50)
        mode_layout.addWidget(self.path_mode_btn)

        mode_layout.addStretch()

        self.clear_selection_btn = QPushButton("清除选择")
        self.clear_selection_btn.setMinimumWidth(70)
        mode_layout.addWidget(self.clear_selection_btn)

        selection_layout.addLayout(mode_layout)

        self.image_view = SelectionCanvas()

        # 选择状态
        self.selection_status = QLabel("点选或划线，复杂主体建议框选")
        self.selection_status.setTextFormat(Qt.PlainText)
        role(self.selection_status, "hint")
        self.selection_status.setWordWrap(True)
        actions = QHBoxLayout()
        selection_layout.addWidget(self.selection_status)
        self._next_candidate = 0
        self.candidate_btn = QPushButton("换轮廓")
        self.candidate_btn.setToolTip("切换本次分割的其他候选轮廓，无需重新推理")
        self.candidate_btn.hide()
        self.candidate_btn.clicked.connect(
            lambda: self.candidate_requested.emit(self._next_candidate)
        )
        selection_layout.addWidget(self.candidate_btn)
        self.overlay_controls = QWidget()
        overlay_layout = QVBoxLayout(self.overlay_controls)
        overlay_layout.setContentsMargins(0, 0, 0, 0)
        adjustment = QHBoxLayout()
        overlay_layout.addLayout(adjustment)
        adjustment.setContentsMargins(0, 4, 0, 4)
        adjustment.addWidget(QLabel("选区叠加"))
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.setAccessibleName("选区叠加不透明度")
        self.opacity.setToolTip("仅改变预览，蒙版与导出结果保持不变")
        self.opacity.installEventFilter(self._wheel_blocker)
        self.opacity.valueChanged.connect(self.image_view.set_opacity)
        adjustment.addWidget(self.opacity, 1)
        percent = QLabel("50%")
        percent.setObjectName("hint")
        percent.setMinimumWidth(40)
        percent.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.opacity.valueChanged.connect(lambda value: percent.setText(f"{value}%"))
        adjustment.addWidget(percent)
        swatches = QHBoxLayout()
        swatches.addWidget(QLabel("标记颜色"))
        swatches.addStretch()
        self.tints = QButtonGroup(self)
        for name, color in (
            ("蓝色", "#458aff"),
            ("薄荷绿", "#19d69b"),
            ("珊瑚红", "#ff596c"),
            ("琥珀色", "#ffb329"),
        ):
            button = QPushButton()
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setFixedSize(24, 24)
            button.setToolTip(name + " · 仅改变选区预览")
            button.setAccessibleName(name + "选区叠加")
            button.setStyleSheet(
                f"QPushButton {{background:{color};border:2px solid transparent;border-radius:12px;padding:0;}}"
                "QPushButton:checked {border:2px solid #ffffff; color:#101422; font-weight:bold;}"
                "QPushButton:hover, QPushButton:focus {border:2px solid #292154;}"
            )
            button.toggled.connect(
                lambda checked, b=button: b.setText("✓" if checked else "")
            )
            button.clicked.connect(lambda checked, c=color: self.image_view.set_tint(c))
            self.tints.addButton(button)
            swatches.addWidget(button)
        self.tints.buttons()[0].setChecked(True)
        overlay_layout.addLayout(swatches)
        self.overlay_controls.hide()
        selection_layout.addWidget(self.overlay_controls)
        self.import_mask_btn = QPushButton("导入蒙版…")
        self.import_mask_btn.setToolTip(
            "使用同尺寸图片的透明通道或灰度值，保留半透明边缘"
        )
        self.import_mask_btn.setEnabled(False)
        actions.addWidget(self.import_mask_btn)
        self.alpha_btn = QPushButton("使用透明通道")
        self.alpha_btn.setToolTip("直接使用当前图片的透明度作为选区，保留半透明边缘")
        self.alpha_btn.setEnabled(False)
        actions.addWidget(self.alpha_btn)
        selection_layout.addLayout(actions)
        actions = QHBoxLayout()
        self.effect = QComboBox()
        self.effect.setAccessibleName("主体处理方式")
        self.effect.installEventFilter(self._wheel_blocker)
        from .cutout_dialog import EFFECTS

        for label, mode in EFFECTS:
            self.effect.addItem(label, mode)
        actions.addWidget(self.effect, 1)
        self.cutout_btn = QPushButton("编辑与导出…")
        self.cutout_btn.setToolTip(
            "用画笔修正选区，导出透明 PNG、纯色背景、虚化背景或蒙版"
        )
        self.cutout_btn.setProperty("primary", True)
        self.cutout_btn.setEnabled(False)
        actions.addWidget(self.cutout_btn)
        selection_layout.addLayout(actions)

        selection_layout.addStretch()
        tip = QLabel("滚轮缩放，中键拖动。编辑时可用画笔补选或擦除。")
        tip.setWordWrap(True)
        tip.setObjectName("hint")
        selection_layout.insertWidget(1, tip)
        self.source = QComboBox()
        self.source.addItems(["当前图片", "已选主体", "多视角图片"])
        self.source.setAccessibleName("生成来源")
        self.source.installEventFilter(self._wheel_blocker)
        layout.addWidget(QLabel("生成来源"))
        layout.addWidget(self.source)

        # 预览区域
        self.preview_group = QGroupBox("3D 预览")
        preview_layout = QVBoxLayout(self.preview_group)
        hint = QLabel("单图生成的是可见面的浮雕，背面沿用正面的颜色。")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        preview_layout.addWidget(hint)
        self.stale = QLabel(
            "图片或选区已更改。预览和导出仍使用上次生成的结果，请按需重新生成。"
        )
        self.stale.setWordWrap(True)
        self.stale.setObjectName("warning")
        preview_layout.addWidget(self.stale)

        self.preview = AnimationPreview()

        timeline = QHBoxLayout()
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setAccessibleName("预览帧")
        self.timeline.installEventFilter(self._wheel_blocker)
        self.frame_label = QLabel()
        self.save_frame_btn = QAction("当前帧 PNG…", self)
        self.export_model_btn = QAction("静态模型…", self)
        self.export_rotation_btn = QAction("旋转模型 GLB / glTF…", self)
        self.export_gif_btn = QAction("GIF 动画…", self)
        self.export_video_btn = QAction("视频 MP4 / AVI…", self)
        timeline.addWidget(self.timeline, 1)
        timeline.addWidget(self.frame_label)
        preview_layout.addLayout(timeline)

        # 播放控制
        control_layout = QHBoxLayout()

        self.play_btn = QPushButton("播放")
        self.play_btn.setCheckable(True)
        self.play_btn.setProperty("glyph", "play")
        control_layout.addWidget(self.play_btn)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.setProperty("glyph", "stop")
        control_layout.addWidget(self.stop_btn)

        control_layout.addStretch()

        # 帧率控制
        control_layout.addWidget(QLabel("帧率:"))
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(10, 60)
        self.fps_spin.setValue(30)
        self.fps_spin.setSuffix(" fps")
        self.fps_spin.installEventFilter(self._wheel_blocker)
        control_layout.addWidget(self.fps_spin)

        preview_layout.addLayout(control_layout)

        # 3D生成参数
        params_group = QGroupBox("生成参数")
        params_layout = QVBoxLayout(params_group)
        params_layout.setSpacing(8)  # 增加间距

        # 深度缩放
        depth_layout = QHBoxLayout()
        depth_label = QLabel("深度强度:")
        depth_label.setFixedWidth(80)  # 固定标签宽度避免重叠
        depth_layout.addWidget(depth_label)
        self.depth_slider = QSlider(Qt.Horizontal)
        self.depth_slider.setRange(10, 150)  # 扩大范围以支持更立体的效果
        self.depth_slider.setValue(70)  # 提高默认值
        self.depth_slider.installEventFilter(self._wheel_blocker)
        depth_layout.addWidget(self.depth_slider)
        self.depth_label = QLabel("0.70")
        self.depth_label.setObjectName("hint")
        self.depth_label.setFixedWidth(45)  # 固定数值宽度
        depth_layout.addWidget(self.depth_label)
        params_layout.addLayout(depth_layout)

        # 网格分辨率
        resolution_layout = QHBoxLayout()
        resolution_label = QLabel("网格分辨率:")
        resolution_label.setFixedWidth(80)
        resolution_layout.addWidget(resolution_label)
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(["128", "256", "512"])
        self.resolution_combo.setCurrentText("256")
        self.resolution_combo.installEventFilter(self._wheel_blocker)
        resolution_layout.addWidget(self.resolution_combo)
        resolution_layout.addStretch()
        params_layout.addLayout(resolution_layout)

        # 旋转轴
        axis_layout = QHBoxLayout()
        axis_label = QLabel("旋转轴:")
        axis_label.setFixedWidth(80)
        axis_layout.addWidget(axis_label)
        self.axis_combo = QComboBox()
        self.axis_combo.addItems(["Y轴 (水平旋转)", "X轴 (垂直旋转)", "Z轴 (滚动)"])
        self.axis_combo.installEventFilter(self._wheel_blocker)
        axis_layout.addWidget(self.axis_combo)
        params_layout.addLayout(axis_layout)

        # 帧数
        frames_layout = QHBoxLayout()
        frames_label = QLabel("动画帧数:")
        frames_label.setFixedWidth(80)
        frames_layout.addWidget(frames_label)
        self.frames_spin = QSpinBox()
        self.frames_spin.setRange(30, 120)
        self.frames_spin.setValue(60)
        self.frames_spin.installEventFilter(self._wheel_blocker)
        frames_layout.addWidget(self.frames_spin)
        frames_layout.addStretch()
        params_layout.addLayout(frames_layout)

        layout.addWidget(params_group)

        # 多视角重建区域
        multiview_group = QGroupBox("多视角3D重建")
        multiview_layout = QVBoxLayout(multiview_group)

        # 说明文字
        multiview_hint = QLabel("按环绕顺序选择同一物体的照片，融合深度生成近似表面")
        multiview_hint.setObjectName("hint")
        multiview_hint.setWordWrap(True)
        multiview_layout.addWidget(multiview_hint)

        # 图片列表显示
        self.multiview_list_label = QLabel("已选择: 0 张图片")
        multiview_layout.addWidget(self.multiview_list_label)

        # 按钮行
        multiview_btn_layout = QHBoxLayout()

        self.add_views_btn = QPushButton("添加图片")
        self.add_views_btn.setMinimumWidth(80)
        multiview_btn_layout.addWidget(self.add_views_btn)

        self.clear_views_btn = QPushButton("清空")
        self.clear_views_btn.setMinimumWidth(60)
        multiview_btn_layout.addWidget(self.clear_views_btn)

        multiview_btn_layout.addStretch()
        multiview_layout.addLayout(multiview_btn_layout)

        # 多视角生成按钮
        self.multiview = multiview_group
        layout.addWidget(multiview_group)

        self.output = QComboBox()
        self.output.addItems(["静态模型", "模型与旋转动画"])
        self.output.setAccessibleName("生成内容")
        self.output.installEventFilter(self._wheel_blocker)
        layout.addWidget(self.output)
        self.generate_btn = QPushButton("生成 3D 模型")
        self.generate_btn.setProperty("primary", True)
        self.generate_btn.setProperty("glyph", "cube")
        self.generate_btn.setMinimumHeight(38)
        layout.addWidget(self.generate_btn)
        self.requirement = QLabel()
        self.requirement.setWordWrap(True)
        layout.addWidget(self.requirement)
        layout.addWidget(self.preview_group)
        layout.addStretch()
        self.source.currentIndexChanged.connect(self._sync_generation)
        self.output.currentIndexChanged.connect(self._sync_generation)
        self.generate_btn.clicked.connect(self._generate)
        self._sync_generation()

    def _sync_generation(self):
        mode = self.source.currentIndex()
        self.multiview.setVisible(mode == 2)
        self.output.setVisible(mode == 0)
        message = ""
        if mode == 2 and len(set(self._multiview_images)) < 2:
            message = "请按顺序添加至少两张不同的照片"
        elif mode == 1 and not self._has_selection:
            message = "请先在「主体与背景」中选择主体"
        elif mode != 2 and self._document_image is None:
            message = "请先打开图片"
        self.requirement.setText(message)
        self.requirement.setVisible(bool(message))
        self.generate_btn.setEnabled(not message)
        animation = mode != 0 or self.output.currentIndex() == 1
        self.generate_btn.setText("生成模型与动画" if animation else "生成 3D 模型")

    def _generate(self):
        mode = self.source.currentIndex()
        if mode == 2:
            self._on_generate_multiview_3d()
        elif mode == 1:
            self.generate_object_3d_requested.emit(self._get_params())
        elif self.output.currentIndex():
            self._on_generate_animation()
        else:
            self._on_generate_3d()

    def _connect_signals(self):
        """连接信号"""
        # 深度滑块
        self.depth_slider.valueChanged.connect(
            lambda v: self.depth_label.setText(f"{v / 100:.2f}")
        )

        self.mode_group = QButtonGroup(self)
        for button, mode in (
            (self.point_mode_btn, "point"),
            (self.box_mode_btn, "box"),
            (self.path_mode_btn, "path"),
        ):
            self.mode_group.addButton(button)
            button.clicked.connect(
                lambda checked, value=mode: self.image_view.set_selection_mode(value)
            )
        self.clear_selection_btn.clicked.connect(self._on_clear_selection)
        self.cutout_btn.clicked.connect(lambda: self.cutout_requested.emit())
        self.import_mask_btn.clicked.connect(lambda: self.import_mask_requested.emit())
        self.alpha_btn.clicked.connect(lambda: self.alpha_requested.emit())

        # 图像点击
        self.image_view.clicked.connect(self._on_image_clicked)
        self.image_view.box_selected.connect(self._on_box_selected)
        self.image_view.path_selected.connect(self._on_path_selected)

        # 播放控制
        self.play_btn.clicked.connect(self._on_play_clicked)
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        self.fps_spin.valueChanged.connect(self.preview.set_frame_rate)
        self.timeline.valueChanged.connect(self._scrub)
        self.preview.frame_changed.connect(self._frame_changed)
        self.save_frame_btn.triggered.connect(self._save_frame)

        # 多视角重建按钮
        self.add_views_btn.clicked.connect(self._on_add_views)
        self.clear_views_btn.clicked.connect(self._on_clear_views)

        # 导出按钮
        self.export_model_btn.triggered.connect(self._export_model)
        self.export_gif_btn.triggered.connect(self._export_gif)
        self.export_video_btn.triggered.connect(self._export_video)
        self.export_rotation_btn.triggered.connect(self._export_rotation)

    def _on_clear_selection(self):
        """清除选择"""
        self.mark_stale()
        self.overlay_controls.hide()
        self.opacity.setValue(50)
        self.preserve_mask = False
        self._has_selection = False
        self.candidate_btn.hide()
        self.cutout_btn.setEnabled(False)
        self._sync_generation()
        self.selection_status.setText("点选或划线，复杂主体建议框选")
        role(self.selection_status, "hint")
        self.selection_cleared.emit()

        self.image_view.set_mask(None)
        self.selection_changed.emit()

    def _on_image_clicked(self, x: int, y: int):
        """图像被点击"""
        self.object_selected.emit(x, y)

    def _on_box_selected(self, x1: int, y1: int, x2: int, y2: int):
        """框选区域"""
        self.object_box_selected.emit(x1, y1, x2, y2)

    def _on_path_selected(self, path_points: list):
        """划线路径选择"""
        self.object_path_selected.emit(path_points)

    def set_selection_result(
        self, success: bool, message: str = "", *, count=0, index=0
    ):
        """设置选择结果"""
        self._has_selection = success
        self.overlay_controls.setVisible(success)
        self._sync_generation()
        self.cutout_btn.setEnabled(success)
        self.selection_changed.emit()
        self.candidate_btn.setVisible(success and count > 1)
        if success and count > 1:
            self._next_candidate = (index + 1) % count
            self.candidate_btn.setText(f"换轮廓 {index + 1}/{count}")
        if success:
            self.selection_status.setText("已选中主体")
            role(self.selection_status, "success")
        else:
            self.image_view.set_mask(None)
            self.selection_status.setText(message or "选择失败，请重试")
            role(self.selection_status, "failure")

    @property
    def selection(self):
        return self.image_view._mask if self._has_selection else None

    def update_selection_preview(self, mask: np.ndarray, *, preserve=False):
        """叠加选区但不复制完整原图。"""
        if mask is not self.selection:
            self.mark_stale()
        self.preserve_mask = preserve
        self.image_view.set_mask(mask)

    def _on_play_clicked(self, checked: bool):
        """播放按钮点击"""
        if checked:
            # 使用当前设置的帧率播放
            self.preview.play(fps=self.fps_spin.value())
            self.play_btn.setText("暂停")
        else:
            self.preview.pause()
            self.play_btn.setText("播放")

    def _on_stop_clicked(self):
        """停止按钮点击"""
        self.preview.stop()
        self.play_btn.setChecked(False)
        self.play_btn.setText("播放")

    def _scrub(self, index):
        self._on_play_clicked(False)
        self.play_btn.setChecked(False)
        self.preview.seek(index)

    def _frame_changed(self, index):
        with QSignalBlocker(self.timeline):
            self.timeline.setValue(index)
        count = len(self._frames)
        self.frame_label.setText(f"{index + 1} / {count}" if count else "—")

    def _get_params(self) -> dict:
        """获取当前参数"""
        axis_map = {"Y轴 (水平旋转)": "y", "X轴 (垂直旋转)": "x", "Z轴 (滚动)": "z"}
        return {
            "depth_scale": self.depth_slider.value() / 100.0,
            "resolution": int(self.resolution_combo.currentText()),
            "axis": axis_map.get(self.axis_combo.currentText(), "y"),
            "frames": self.frames_spin.value(),
        }

    def _on_generate_3d(self):
        """生成3D模型"""
        self.generate_3d_requested.emit(self._get_params())

    def _on_generate_animation(self):
        """生成动画"""
        self.generate_animation_requested.emit(self._get_params())

    def set_image(self, image: np.ndarray, alpha=None):
        """设置图像用于物体选择"""
        self._document_image = image
        self.effect.setCurrentIndex(0)
        self.import_mask_btn.setEnabled(image is not None)
        self.alpha_btn.setEnabled(alpha is not None)
        self._on_clear_selection()
        self.source.setCurrentIndex(0)
        self._on_clear_views()
        self.set_animation([])

    def mark_stale(self):
        if getattr(self, "_mesh", None) is not None or getattr(self, "_frames", None):
            self.stale.show()

    def refresh_pixels(self, image):
        """A grade changes pixels, never the geometry of the current document."""
        if image is self._document_image:
            return
        self.mark_stale()
        self._document_image = image
        self.image_view.set_selection_mode(self.image_view._selection_mode)
        self.candidate_btn.hide()
        self.pixels_changed.emit()

    def set_mesh(self, mesh: Mesh3D, preview=None):
        """设置3D网格"""
        self.set_animation([], mesh=mesh)
        if preview is not None:
            self.preview.set_frames([preview])
            self.save_frame_btn.setEnabled(True)
        elif mesh is not None:
            self._show_mesh_preview(mesh)

    def _show_mesh_preview(self, mesh: Mesh3D):
        """显示网格预览"""
        # 简单的正交投影预览
        h, w = 300, 300
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = [40, 40, 40]

        vertices = mesh.vertices
        colors = (mesh.colors[:, ::-1] * 255).astype(np.uint8)
        projected = (vertices[:, :2] * [120, -120] + [150, 150]).astype(int)
        x, y = projected.T
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        frame[y[valid], x[valid]] = colors[valid]

        self.preview.set_frames([frame])

    def set_animation(self, frames: List[np.ndarray], *, mesh=None, axis="y"):
        """Commit frames and their exact source mesh together, only after a successful render."""
        self.play_btn.setChecked(False)
        self.play_btn.setText("播放")
        self.stale.hide()
        self._frames = frames
        self._mesh = mesh
        self._animation_axis = axis
        with QSignalBlocker(self.timeline):
            self.timeline.setRange(0, max(0, len(frames) - 1))
        self._frame_changed(0)
        for button in (self.timeline, self.play_btn, self.stop_btn):
            button.setEnabled(len(frames) > 1)
        for button in (self.save_frame_btn, self.export_video_btn, self.export_gif_btn):
            button.setEnabled(bool(frames))
        self.export_model_btn.setEnabled(mesh is not None)
        self.export_rotation_btn.setEnabled(mesh is not None)
        self.preview.set_frames(frames)

    def get_current_mesh(self) -> Optional[Mesh3D]:
        """获取当前网格"""
        return self._mesh

    def _export_model(self):
        """导出3D模型"""
        if self._mesh is None:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "提示", "请先生成3D模型")
            return

        # 发射信号给主窗口处理
        self.export_3d_model_requested.emit()

    def _export_gif(self):
        self._choose_export("GIF (*.gif)")

    def _save_frame(self):
        self._scrub(self.preview.index)
        self._choose_export("PNG (*.png)", single=True)

    def _export_rotation(self):
        params = self._get_params()
        axis = self._animation_axis if self._frames else params["axis"]
        count = len(self._frames) or params["frames"]
        self.export_rotation_requested.emit((axis, count / self.fps_spin.value()))

    def _export_video(self):
        self._choose_export("MP4 (*.mp4);;AVI (*.avi)")

    def _choose_export(self, filters, *, single=False):
        from PySide6.QtWidgets import QMessageBox

        if self.preview.current_frame is None or (not single and not self._frames):
            QMessageBox.information(self, "导出动画", "请先生成动画")
            return
        title = "保存此帧" if single else "导出动画"
        path, selected = QFileDialog.getSaveFileName(self, title, "", filters)
        if path:
            if not Path(path).suffix:
                path += selected.split("*")[1].rstrip(")")
                if (
                    Path(path).exists()
                    and QMessageBox.question(
                        self, "覆盖文件", f"{path} 已存在，是否覆盖？"
                    )
                    != QMessageBox.Yes
                ):
                    return
            if f"(*{Path(path).suffix.lower()})" not in filters:
                QMessageBox.warning(self, title, f"请选择支持的格式 {filters}")
                return
            frames = [self.preview.current_frame] if single else self._frames
            self.export_animation_requested.emit(frames, path, self.fps_spin.value())

    def _on_add_views(self):
        """添加多视角图片"""
        # 使用统一的图像选择对话框
        file_paths = pick_images(self.image_db, multi_select=True, parent=self)

        if file_paths:
            self._multiview_images.extend(file_paths)
            self._update_multiview_label()

    def _on_clear_views(self):
        """清空多视角图片"""
        self._multiview_images.clear()
        self._update_multiview_label()

    def _update_multiview_label(self):
        """更新多视角图片数量标签"""
        count = len(self._multiview_images)
        self.multiview_list_label.setText(f"已选择: {count} 张图片")
        # 至少需要2张图片才能进行多视角重建
        self._sync_generation()

    def _on_generate_multiview_3d(self):
        """请求多视角3D重建"""
        if len(self._multiview_images) < 2:
            return
        params = self._get_params()
        params["image_paths"] = self._multiview_images.copy()
        self.generate_multiview_3d_requested.emit(params)

    def get_multiview_images(self) -> List[str]:
        """获取多视角图片路径列表"""
        return self._multiview_images.copy()
