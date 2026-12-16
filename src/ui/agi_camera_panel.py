"""
AGI相机面板
3D生成和动画预览
支持物体选择
"""
from __future__ import annotations
import numpy as np
from typing import Optional, List

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QSlider, QComboBox, QSpinBox, QFileDialog, QSizePolicy, QButtonGroup
)
from PySide6.QtCore import Qt, Signal, QTimer, QEvent, QElapsedTimer, QSignalBlocker
from PySide6.QtGui import QPixmap, QImage, QPainter, QColor
import cv2

from pathlib import Path
# 使用相对导入
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..ai import Mesh3D
from .ui_utils import WheelBlocker, checkerboard, display_image as to_qimage
from ..core.runtime import models_enabled
from ..utils.pixels import blend_pixels
from .image_picker_dialog import pick_images



class ClickableImageLabel(QWidget):
    """可点击的图像控件，用于物体选择"""

    clicked = Signal(int, int)  # 发送点击坐标
    box_selected = Signal(int, int, int, int)  # 发送框选区域
    path_selected = Signal(list)  # 发送划线路径 (list of points)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(280, 350)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)  # 允许扩展
        self.setStyleSheet("background: #1a1a1a; border: 1px solid #404040;")

        # 启用鼠标追踪
        self.setMouseTracking(True)

        self._image = None
        self._alpha = None
        self._checker = checkerboard()
        self._mask = None
        self._pixmap = None
        self._display_scale = 1.0
        self._offset_x = 0
        self._offset_y = 0
        self._selection_mode = "point"  # "point", "box", or "path"
        self._box_start = None
        self._box_end = None
        self._drawing_box = False

        # 划线路径相关
        self._path_points = []  # 划线的点集合 (屏幕坐标)
        self._path_img_points = []  # 划线的点集合 (图像坐标)
        self._drawing_path = False

        # 事件处理状态变量（用于统一的拖拽/框选检测）
        self._press_pos = None  # 按下时的屏幕坐标
        self._press_img_pos = None  # 按下时的图像坐标
        self._is_dragging = False  # 是否正在拖动
        self._drag_threshold = 10  # 拖动阈值（像素），超过此距离才认为是框选

    def set_image(self, image: np.ndarray, alpha=None):
        """设置图像"""
        self._image = image
        self._alpha = alpha
        self._mask = None
        self.set_selection_mode(self._selection_mode)
        self._update_display()

    def set_mask(self, mask):
        self._mask = mask
        self._update_display()

    def set_selection_mode(self, mode: str):
        """设置选择模式 ('point', 'box', 或 'path')"""
        self._selection_mode = mode
        self._press_pos = None
        self._press_img_pos = None
        self._is_dragging = False
        self._box_start = None
        self._box_end = None
        self._drawing_box = False
        self._path_points = []
        self._path_img_points = []
        self._drawing_path = False

    def _update_display(self):
        """更新显示"""
        if self._image is None:
            self._pixmap = None
            self.update()
            return

        h, w = self._image.shape[:2]
        max_w = self.width() - 10
        max_h = self.height() - 10

        if max_w <= 0 or max_h <= 0:
            return

        scale = min(max_w / w, max_h / h)
        self._display_scale = scale

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        self._offset_x = (self.width() - new_w) // 2
        self._offset_y = (self.height() - new_h) // 2

        display_image = cv2.resize(self._image, (new_w, new_h))
        if self._alpha is not None:
            # Flatten the small preview before drawing the mask and selection
            # guides, so a box remains visible even over fully transparent areas.
            alpha = cv2.resize(self._alpha, (new_w, new_h))
            frame = QImage(new_w, new_h, QImage.Format_RGB32)
            with QPainter(frame) as painter:
                painter.drawTiledPixmap(frame.rect(), self._checker)
                painter.drawImage(0, 0, to_qimage(display_image, alpha))
            frame = frame.convertToFormat(QImage.Format_BGR888)
            display_image = np.ndarray(
                (new_h, new_w, 3), np.uint8, buffer=frame.bits(),
                strides=(frame.bytesPerLine(), 3, 1),
            )
        if self._mask is not None:
            # Composite the selection only at preview resolution.
            mask = cv2.resize(self._mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            tint = np.full_like(display_image, (255, 127, 0))
            cv2.addWeighted(display_image, 0.5, tint, 0.5, 0, dst=tint)
            display_image = blend_pixels(tint, display_image, mask)
            outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(display_image, outlines, -1, (45, 230, 140), 1)

        # 如果正在绘制框选
        if self._drawing_box and self._box_start and self._box_end:
            x1 = int(self._box_start[0] * scale)
            y1 = int(self._box_start[1] * scale)
            x2 = int(self._box_end[0] * scale)
            y2 = int(self._box_end[1] * scale)
            cv2.rectangle(display_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 如果正在绘制划线路径
        if self._drawing_path and len(self._path_img_points) > 1:
            # 将图像坐标的路径点转换为显示坐标
            scaled_points = [(int(p[0] * scale), int(p[1] * scale)) for p in self._path_img_points]
            # 绘制路径
            for i in range(len(scaled_points) - 1):
                cv2.line(display_image, scaled_points[i], scaled_points[i+1], (0, 255, 255), 3)
            # 绘制点
            for pt in scaled_points:
                cv2.circle(display_image, pt, 3, (255, 0, 0), -1)

        self._pixmap = QPixmap.fromImage(to_qimage(display_image))
        self.update()

    def paintEvent(self, event):
        """绘制事件"""
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(26, 26, 26))

        if self._pixmap:
            painter.drawPixmap(self._offset_x, self._offset_y, self._pixmap)
        else:
            painter.setPen(QColor(150, 150, 150))
            painter.drawText(self.rect(), Qt.AlignCenter, "请先加载图像")

    def _screen_to_image_coords(self, x: int, y: int) -> tuple:
        """将屏幕坐标转换为图像坐标"""
        if self._image is None:
            return (0, 0)

        img_x = int((x - self._offset_x) / self._display_scale)
        img_y = int((y - self._offset_y) / self._display_scale)

        h, w = self._image.shape[:2]
        img_x = max(0, min(w - 1, img_x))
        img_y = max(0, min(h - 1, img_y))

        return (img_x, img_y)

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton:
            if self._image is None:
                return

            pos = event.position().toPoint()
            if self._pixmap is None or not self._pixmap.rect().translated(
                self._offset_x, self._offset_y
            ).contains(pos):
                return
            screen_x, screen_y = pos.x(), pos.y()
            img_x, img_y = self._screen_to_image_coords(screen_x, screen_y)

            # 记录按下位置
            self._press_pos = (screen_x, screen_y)
            self._press_img_pos = (img_x, img_y)
            self._is_dragging = False

            # 如果是框选模式，准备框选
            if self._selection_mode == "box":
                self._box_start = (img_x, img_y)
                self._box_end = None
                self._drawing_box = True

            # 如果是划线模式，开始划线
            elif self._selection_mode == "path":
                self._path_points = [(screen_x, screen_y)]
                self._path_img_points = [(img_x, img_y)]
                self._drawing_path = True

            # 接受事件
            event.accept()

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if self._press_pos is None or self._image is None:
            return

        screen_x, screen_y = event.position().toPoint().toTuple()

        # 框选模式：更新框选区域
        if self._selection_mode == "box" and self._drawing_box:
            img_x, img_y = self._screen_to_image_coords(screen_x, screen_y)
            self._box_end = (img_x, img_y)
            self._is_dragging = True
            self._update_display()
            event.accept()

        # 划线模式：记录路径点
        elif self._selection_mode == "path" and self._drawing_path:
            img_x, img_y = self._screen_to_image_coords(screen_x, screen_y)
            # 避免点太密集，保持一定间距
            if len(self._path_points) == 0 or \
               (abs(screen_x - self._path_points[-1][0]) > 3 or abs(screen_y - self._path_points[-1][1]) > 3):
                self._path_points.append((screen_x, screen_y))
                self._path_img_points.append((img_x, img_y))
                self._is_dragging = True
                self._update_display()
            event.accept()

        # 点选模式：检测是否有足够拖动距离（用于自动切换到框选）
        elif self._selection_mode == "point":
            dx = abs(screen_x - self._press_pos[0])
            dy = abs(screen_y - self._press_pos[1])
            distance = (dx * dx + dy * dy) ** 0.5
            if distance > self._drag_threshold:
                self._is_dragging = True

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() != Qt.LeftButton or self._press_pos is None:
            return

        screen_x, screen_y = event.position().toPoint().toTuple()
        img_x, img_y = self._screen_to_image_coords(screen_x, screen_y)

        if self._selection_mode == "box" and self._drawing_box:
            # 框选模式：发送框选信号
            self._box_end = (img_x, img_y)
            self._drawing_box = False

            if self._box_start and self._box_end:
                x1, y1 = self._box_start
                x2, y2 = self._box_end
                # 确保坐标顺序正确
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                # 只有当框选区域足够大时才发送信号
                if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
                    self.box_selected.emit(x1, y1, x2, y2)

            self._update_display()

        elif self._selection_mode == "path" and self._drawing_path:
            # 划线模式：发送路径信号
            self._drawing_path = False
            if self._path_img_points[-1] != (img_x, img_y):
                self._path_img_points.append((img_x, img_y))

            if len(self._path_img_points) > 2:
                # 闭合路径（自动连接起点和终点）
                self.path_selected.emit(self._path_img_points.copy())

            # 清除路径显示
            self._path_points = []
            self._path_img_points = []
            self._update_display()

        else:
            # 点选模式：发送点选信号
            if self._press_img_pos and not self._is_dragging:
                x, y = self._press_img_pos
                self.clicked.emit(x, y)

        # 重置状态
        self._press_pos = None
        self._press_img_pos = None
        self._is_dragging = False
        self._box_start = None
        self._box_end = None

        event.accept()

    def resizeEvent(self, event):
        """调整大小事件"""
        super().resizeEvent(event)
        self._update_display()


class AnimationPreview(QLabel):
    """Play or scrub the rendered frames while keeping the originals intact."""

    frame_changed = Signal(int)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(280, 350)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background: #1a1a1a; border: 1px solid #404040;")
        self._frames = []
        self._current_frame = 0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._next_frame)
        self._clock = QElapsedTimer()
        self.set_frames([])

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
        preview = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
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
    local_grade_requested = Signal()
    import_mask_requested = Signal()
    alpha_requested = Signal()
    selection_cleared = Signal()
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
        self._pending_image = None
        self._pending_alpha = None
        self._multiview_images: List[str] = []  # 多视角图片路径列表
        self.image_db = None  # 图像数据库引用
        self._setup_ui()
        self._connect_signals()
        self.set_animation([])

        # 注意:不再使用全局事件过滤器，所有鼠标事件由 ClickableImageLabel 直接处理

    def set_database(self, image_db):
        """设置图像数据库"""
        self.image_db = image_db

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # 物体选择区域
        selection_group = QGroupBox("主体选择与抠图")
        selection_group.setStyleSheet("QPushButton {padding: 6px 9px;}")
        selection_layout = QVBoxLayout(selection_group)

        # 选择模式 - 放在图像上方
        mode_layout = QHBoxLayout()
        self.segment_backend = QComboBox()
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
            self.segment_backend.setCurrentIndex(self.segment_backend.findData("grabcut"))
            self.segment_backend.setEnabled(False)
            self.segment_backend.setToolTip("本次启动已停用 AI 模型")
        mode_layout.addWidget(self.segment_backend)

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

        # 图像视图 - 放在按钮下方
        self.image_view = ClickableImageLabel()
        selection_layout.addWidget(self.image_view)

        # 选择状态
        self.selection_status = QLabel("点选或划线，复杂主体建议框选")
        self.selection_status.setTextFormat(Qt.PlainText)
        self.selection_status.setStyleSheet("color: #888;")
        self.selection_status.setWordWrap(True)
        actions = QHBoxLayout()
        actions.addWidget(self.selection_status, 1)
        self._next_candidate = 0
        self.candidate_btn = QPushButton("换轮廓")
        self.candidate_btn.setToolTip("切换本次分割的其他候选轮廓，无需重新推理")
        self.candidate_btn.hide()
        self.candidate_btn.clicked.connect(
            lambda: self.candidate_requested.emit(self._next_candidate)
        )
        actions.addWidget(self.candidate_btn)
        self.import_mask_btn = QPushButton("导入蒙版…")
        self.import_mask_btn.setToolTip("使用同尺寸图片的透明通道或灰度值，保留半透明边缘")
        self.import_mask_btn.setEnabled(False)
        actions.addWidget(self.import_mask_btn)
        self.alpha_btn = QPushButton("使用透明通道")
        self.alpha_btn.setToolTip("直接使用当前图片的透明度作为选区，保留半透明边缘")
        self.alpha_btn.setEnabled(False)
        actions.addWidget(self.alpha_btn)
        selection_layout.addLayout(actions)
        actions = QHBoxLayout()
        self.local_grade_btn = QPushButton("局部调色…")
        self.local_grade_btn.setToolTip("为主体与背景分别套用配方，调整强度并导出副本")
        self.local_grade_btn.setEnabled(False)
        actions.addWidget(self.local_grade_btn)
        self.cutout_btn = QPushButton("抠图与换背景…")
        self.cutout_btn.setToolTip("用画笔修正选区，导出透明 PNG、纯色背景、虚化背景或蒙版")
        self.cutout_btn.setProperty("primary", True)
        self.cutout_btn.setEnabled(False)
        actions.addWidget(self.cutout_btn)
        selection_layout.addLayout(actions)

        layout.addWidget(selection_group)

        # 预览区域
        self.preview_group = QGroupBox("3D 预览")
        preview_layout = QVBoxLayout(self.preview_group)
        hint = QLabel("单图生成的是可见面的浮雕，背面沿用正面的颜色。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #bbb; font-size: 11px;")
        preview_layout.addWidget(hint)

        self.preview = AnimationPreview()
        preview_layout.addWidget(self.preview)

        timeline = QHBoxLayout()
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setAccessibleName("预览帧")
        self.timeline.installEventFilter(self._wheel_blocker)
        self.frame_label = QLabel()
        self.save_frame_btn = QPushButton("保存此帧…")
        self.save_frame_btn.setToolTip("按渲染尺寸保存当前帧为 PNG")
        timeline.addWidget(self.timeline, 1)
        timeline.addWidget(self.frame_label)
        timeline.addWidget(self.save_frame_btn)
        preview_layout.addLayout(timeline)

        # 播放控制
        control_layout = QHBoxLayout()

        self.play_btn = QPushButton("播放")
        self.play_btn.setCheckable(True)
        control_layout.addWidget(self.play_btn)

        self.stop_btn = QPushButton("停止")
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
        layout.addWidget(self.preview_group)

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
        multiview_hint.setStyleSheet("color: #888; font-size: 11px;")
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
        self.generate_multiview_3d_btn = QPushButton("多视角3D重建")
        self.generate_multiview_3d_btn.setMinimumHeight(40)
        self.generate_multiview_3d_btn.setEnabled(False)
        self.generate_multiview_3d_btn.setStyleSheet("QPushButton:disabled { color: #666; }")
        multiview_layout.addWidget(self.generate_multiview_3d_btn)

        layout.addWidget(multiview_group)

        # 生成按钮
        btn_layout = QVBoxLayout()

        self.generate_3d_btn = QPushButton("生成整图3D模型")
        self.generate_3d_btn.setMinimumHeight(40)
        btn_layout.addWidget(self.generate_3d_btn)

        self.generate_object_3d_btn = QPushButton("生成选中物体3D")
        self.generate_object_3d_btn.setMinimumHeight(40)
        self.generate_object_3d_btn.setEnabled(False)
        self.generate_object_3d_btn.setStyleSheet("QPushButton:disabled { color: #666; }")
        btn_layout.addWidget(self.generate_object_3d_btn)

        self.generate_anim_btn = QPushButton("生成旋转动画")
        self.generate_anim_btn.setMinimumHeight(40)
        btn_layout.addWidget(self.generate_anim_btn)

        layout.addLayout(btn_layout)

        # 导出按钮
        export_group = QGroupBox("导出")
        export_layout = QVBoxLayout(export_group)
        formats = QHBoxLayout()

        self.export_model_btn = QPushButton("静态模型…")
        formats.addWidget(self.export_model_btn)

        self.export_gif_btn = QPushButton("GIF…")
        formats.addWidget(self.export_gif_btn)

        self.export_video_btn = QPushButton("视频…")
        formats.addWidget(self.export_video_btn)
        export_layout.addLayout(formats)
        self.export_rotation_btn = QPushButton("导出旋转模型 · GLB / glTF…")
        self.export_rotation_btn.setToolTip(
            "导出带旋转关键帧的单文件模型。动画采用预览的轴和帧数，时长随帧率调整。"
            "只有静态模型时使用当前参数，无需渲染整段视频。"
        )
        export_layout.addWidget(self.export_rotation_btn)

        layout.addWidget(export_group)

        layout.addStretch()

    def eventFilter(self, watched, event):
        # Fit the selection controls in the visible part of the scroll area.
        if event.type() == QEvent.Resize and watched is self.parentWidget():
            height = max(170, min(350, event.size().height() - 195))
            self.image_view.setMinimumHeight(height)
            self.preview.setMinimumHeight(height)
        return super().eventFilter(watched, event)

    def _connect_signals(self):
        """连接信号"""
        # 深度滑块
        self.depth_slider.valueChanged.connect(
            lambda v: self.depth_label.setText(f"{v/100:.2f}")
        )

        self.mode_group = QButtonGroup(self)
        for button, mode in ((self.point_mode_btn, "point"),
                             (self.box_mode_btn, "box"), (self.path_mode_btn, "path")):
            self.mode_group.addButton(button)
            button.setStyleSheet("QPushButton:checked {background: #196399; border-color: #70caff;}")
            button.clicked.connect(lambda checked, value=mode: self.image_view.set_selection_mode(value))
        self.clear_selection_btn.clicked.connect(self._on_clear_selection)
        self.cutout_btn.clicked.connect(lambda: self.cutout_requested.emit())
        self.local_grade_btn.clicked.connect(lambda: self.local_grade_requested.emit())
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
        self.save_frame_btn.clicked.connect(self._save_frame)

        # 生成按钮
        self.generate_3d_btn.clicked.connect(self._on_generate_3d)
        self.generate_object_3d_btn.clicked.connect(self._on_generate_object_3d)
        self.generate_anim_btn.clicked.connect(self._on_generate_animation)

        # 多视角重建按钮
        self.add_views_btn.clicked.connect(self._on_add_views)
        self.clear_views_btn.clicked.connect(self._on_clear_views)
        self.generate_multiview_3d_btn.clicked.connect(self._on_generate_multiview_3d)

        # 导出按钮
        self.export_model_btn.clicked.connect(self._export_model)
        self.export_gif_btn.clicked.connect(self._export_gif)
        self.export_video_btn.clicked.connect(self._export_video)
        self.export_rotation_btn.clicked.connect(self._export_rotation)

    def _on_clear_selection(self):
        """清除选择"""
        self._has_selection = False
        self.candidate_btn.hide()
        self.cutout_btn.setEnabled(False)
        self.local_grade_btn.setEnabled(False)
        self.generate_object_3d_btn.setEnabled(False)
        self.selection_status.setText("点选或划线，复杂主体建议框选")
        self.selection_status.setStyleSheet("color: #888;")
        self.selection_cleared.emit()

        # 恢复原始图像显示（清除选择高亮）
        if hasattr(self, '_pending_image') and self._pending_image is not None:
            self.image_view.set_image(self._pending_image, self._pending_alpha)

    def _on_image_clicked(self, x: int, y: int):
        """图像被点击"""
        self.object_selected.emit(x, y)

    def _on_box_selected(self, x1: int, y1: int, x2: int, y2: int):
        """框选区域"""
        self.object_box_selected.emit(x1, y1, x2, y2)

    def _on_path_selected(self, path_points: list):
        """划线路径选择"""
        self.object_path_selected.emit(path_points)

    def _on_generate_object_3d(self):
        """从选中物体生成3D"""
        self.generate_object_3d_requested.emit(self._get_params())

    def set_selection_result(self, success: bool, message: str = "", *, count=0, index=0):
        """设置选择结果"""
        self._has_selection = success
        self.generate_object_3d_btn.setEnabled(success)
        self.cutout_btn.setEnabled(success)
        self.local_grade_btn.setEnabled(success)
        self.candidate_btn.setVisible(success and count > 1)
        if success and count > 1:
            self._next_candidate = (index + 1) % count
            self.candidate_btn.setText(f"换轮廓 {index + 1}/{count}")
        if success:
            self.selection_status.setText("已选中主体")
            self.selection_status.setStyleSheet("color: #4CAF50;")
        else:
            self.image_view.set_mask(None)
            self.selection_status.setText(message or "选择失败，请重试")
            self.selection_status.setStyleSheet("color: #f44336;")

    @property
    def selection(self):
        return self.image_view._mask if self._has_selection else None

    def update_selection_preview(self, mask: np.ndarray, *, preserve=False):
        """叠加选区但不复制完整原图。"""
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
        self.frame_label.setText(f"{index+1} / {count}" if count else "—")

    def _get_params(self) -> dict:
        """获取当前参数"""
        axis_map = {"Y轴 (水平旋转)": "y", "X轴 (垂直旋转)": "x", "Z轴 (滚动)": "z"}
        return {
            "depth_scale": self.depth_slider.value() / 100.0,
            "resolution": int(self.resolution_combo.currentText()),
            "axis": axis_map.get(self.axis_combo.currentText(), "y"),
            "frames": self.frames_spin.value()
        }

    def _on_generate_3d(self):
        """生成3D模型"""
        self.generate_3d_requested.emit(self._get_params())

    def _on_generate_animation(self):
        """生成动画"""
        self.generate_animation_requested.emit(self._get_params())

    def set_image(self, image: np.ndarray, alpha=None):
        """设置图像用于物体选择"""
        self._pending_image = image
        self._pending_alpha = alpha
        self.import_mask_btn.setEnabled(image is not None)
        self.alpha_btn.setEnabled(alpha is not None)
        self._on_clear_selection()
        self.set_animation([])

    def showEvent(self, event):
        """面板显示事件"""
        super().showEvent(event)
        # 如果有待设置的图像，在显示后重新更新显示
        if hasattr(self, '_pending_image') and self._pending_image is not None:
            self.image_view._update_display()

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
                if Path(path).exists() and QMessageBox.question(
                    self, "覆盖文件", f"{path} 已存在，是否覆盖？"
                ) != QMessageBox.Yes:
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
        self.generate_multiview_3d_btn.setEnabled(count >= 2)

    def _on_generate_multiview_3d(self):
        """请求多视角3D重建"""
        if len(self._multiview_images) < 2:
            return
        params = self._get_params()
        params['image_paths'] = self._multiview_images.copy()
        self.generate_multiview_3d_requested.emit(params)

    def get_multiview_images(self) -> List[str]:
        """获取多视角图片路径列表"""
        return self._multiview_images.copy()
