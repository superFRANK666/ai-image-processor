"""
图像查看器组件
支持缩放、平移、对比视图
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient, QWheelEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .style_sheet import colors
from .ui_utils import WheelBlocker, checkerboard, display_image
from .visuals import landscape


class ImageLabel(QLabel):
    """可交互的图像标签"""

    zoom_changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self._dropping = False
        self.welcome = QWidget(self)
        layout = QVBoxLayout(self.welcome)
        layout.setSpacing(10)
        layout.setContentsMargins(4, 0, 4, 0)
        print_art = QLabel()
        print_art.setPixmap(landscape())
        title = QLabel("将照片拖到这里")
        title.setObjectName("welcome")
        note = QLabel("拖入多张图片或文件夹可批量导出")
        note.setObjectName("hint")
        self.open_btn = QPushButton("打开图片")
        self.open_btn.setProperty("primary", True)
        self.open_btn.setProperty("glyph", "open")
        self.open_btn.setMinimumSize(132, 38)
        self.open_btn.setCursor(Qt.PointingHandCursor)
        for widget in (print_art, title, note, self.open_btn):
            layout.addWidget(widget, 0, Qt.AlignCenter)
        center = QVBoxLayout(self)
        center.setContentsMargins(0, 0, 0, 0)
        center.addWidget(self.welcome, 0, Qt.AlignCenter)
        self.checker = checkerboard()
        self._image = None
        self._original = None
        self._zoom = 1.0
        self._min_zoom = 0.001
        self._max_zoom = 10.0
        self._pan_start = None
        self._pan_offset = QPoint()
        self._compare_position = 0.5
        self._fit = False

    def set_image(self, image, alpha=None):
        self.welcome.hide()
        self._image = display_image(image, alpha)
        self.update()

    def set_compare_mode(self, original, processed, alpha=None):
        self.setFocusPolicy(Qt.StrongFocus if original is not None else Qt.NoFocus)
        if original is None:
            self.unsetCursor()
        else:
            self.setCursor(Qt.SplitHCursor)
            self.setFocus()
        self._original = (
            display_image(original, alpha) if original is not None else None
        )
        if processed is not None:
            self.set_image(processed, alpha)
        self.update()

    def _target(self):
        size = self._image.size() * self._zoom
        width, height = max(1, size.width()), max(1, size.height())
        x = max(0, (width - self.width()) // 2)
        y = max(0, (height - self.height()) // 2)
        self._pan_offset = QPoint(
            max(-x, min(x, self._pan_offset.x())), max(-y, min(y, self._pan_offset.y()))
        )
        rect = QRect(0, 0, width, height)
        rect.moveCenter(self.rect().center() + self._pan_offset)
        return rect

    def drop_hint(self, active):
        self._dropping = active
        self.update()

    def paintEvent(self, event):
        theme = colors(self)
        if self._image is None or self._dropping:
            with QPainter(self) as painter:
                painter.setRenderHint(QPainter.Antialiasing)
                painter.fillRect(self.rect(), QColor(theme["canvas"]))
                glow = QRadialGradient(
                    self.rect().center(), min(self.width(), self.height()) * 0.68
                )
                glow.setColorAt(0, QColor(135, 98, 244, 49 if self._dropping else 28))
                glow.setColorAt(1, QColor(135, 98, 244, 0))
                painter.fillRect(self.rect(), glow)
                painter.setPen(
                    QPen(
                        QColor(theme["accent"] if self._dropping else theme["line"]),
                        1.5,
                        Qt.DashLine,
                    )
                )
                painter.drawRoundedRect(self.rect().adjusted(20, 20, -20, -20), 16, 16)
                if self._image is not None:
                    painter.setPen(QColor(theme["accent"]))
                    painter.drawText(
                        self.rect(), Qt.AlignCenter, "松开以打开图片或批量导出"
                    )
            return
        # 让 Qt 裁剪到视口，高倍缩放不创建巨型位图。
        target = self._target()
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(theme["canvas"]))
            painter.setRenderHint(QPainter.SmoothPixmapTransform, self._zoom < 1)
            if self._image.hasAlphaChannel():
                painter.drawTiledPixmap(target.intersected(self.rect()), self.checker)
            if self._original is None:
                painter.drawImage(target, self._image)
                return
            # Paint disjoint halves. Layering one photo over another would
            # double the opacity of semitransparent pixels during comparison.
            split = int(target.width() * self._compare_position)
            x = target.x() + split
            painter.setClipRect(target.x(), target.y(), split, target.height())
            painter.drawImage(target, self._original)
            painter.setClipRect(x, target.y(), target.width() - split, target.height())
            painter.drawImage(target, self._image)
            painter.setClipping(False)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(QColor("white"), 2))
            painter.drawLine(x, target.top(), x, target.bottom())
            visible = self.rect().intersected(target)
            if visible.height() >= 112 and visible.width() >= 220:
                painter.setBrush(QColor(22, 23, 37, 210))
                painter.drawEllipse(QPoint(x, visible.center().y()), 14, 14)
                painter.drawText(
                    QRect(x - 14, visible.center().y() - 14, 28, 28),
                    Qt.AlignCenter,
                    "‹  ›",
                )
                for left, label in (
                    (visible.left() + 10, "原图"),
                    (visible.right() - 66, "效果"),
                ):
                    if (label == "原图" and left + 56 < x) or (
                        label == "效果" and left > x
                    ):
                        box = QRect(left, visible.top() + 10, 56, 25)
                        painter.setPen(Qt.NoPen)
                        painter.drawRoundedRect(box, 7, 7)
                        painter.setPen(QColor("white"))
                        painter.drawText(box, Qt.AlignCenter, label)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit:
            self.fit_to_view()

    def zoom_in(self):
        """放大"""
        self.set_zoom(self._zoom * 1.25)

    def zoom_out(self):
        """缩小"""
        self.set_zoom(self._zoom / 1.25)

    def set_zoom(self, zoom: float):
        """设置缩放比例"""
        self._zoom = max(self._min_zoom, min(self._max_zoom, zoom))
        self._fit = False
        self.update()
        self.zoom_changed.emit(self._zoom)

    def fit_to_view(self):
        """适应视图"""
        if self._image is None:
            return
        self._pan_offset = QPoint()
        self.set_zoom(
            min(
                self.width() / self._image.width(),
                self.height() / self._image.height(),
                1.0,
            )
        )
        self._fit = True

    def wheelEvent(self, event: QWheelEvent):
        """鼠标滚轮缩放"""
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_in()
        else:
            self.zoom_out()

    def mousePressEvent(self, event):
        if self._image is None:
            return
        if event.button() == Qt.LeftButton and self._original is not None:
            self._update_compare_position(event.position().toPoint())
        elif event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        if self._pan_start is not None:
            self._pan_offset += pos - self._pan_start
            self._pan_start = pos
            self.update()
        elif self._original is not None and event.buttons() & Qt.LeftButton:
            self._update_compare_position(pos)

    def mouseReleaseEvent(self, event):
        self._pan_start = None
        if self._original is not None:
            self.setCursor(Qt.SplitHCursor)
        else:
            self.unsetCursor()

    def keyPressEvent(self, event):
        if self._original is not None and event.key() in (
            Qt.Key_Left,
            Qt.Key_Right,
            Qt.Key_Home,
        ):
            step = 0.1 if event.modifiers() & Qt.ShiftModifier else 0.01
            if event.key() == Qt.Key_Home:
                self._compare_position = 0.5
            else:
                direction = -1 if event.key() == Qt.Key_Left else 1
                self._compare_position = max(
                    0.0, min(1.0, self._compare_position + direction * step)
                )
            self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def _update_compare_position(self, pos):
        rect = self._target()
        self._compare_position = max(0.0, min(1.0, (pos.x() - rect.x()) / rect.width()))
        self.update()


class ImageViewer(QWidget):
    """图像查看器"""

    def __init__(self, canvas=None):
        super().__init__()
        self.image_label = canvas or ImageLabel()
        self._wheel_blocker = WheelBlocker(self)
        self._setup_ui()

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # 滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setAlignment(Qt.AlignCenter)

        # 图像标签
        self.image_label.setToolTip(
            "滚轮缩放，拖动平移。对比时左键移动分界线，中键平移"
        )
        scroll_area.setWidget(self.image_label)

        layout.addWidget(scroll_area)

        # 底部工具栏
        toolbar = QFrame()
        toolbar.setObjectName("zoomBar")
        toolbar.setFixedHeight(46)
        layout.setSpacing(0)
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(10, 5, 10, 5)

        # 缩放控制
        zoom_out_btn = QPushButton()
        zoom_out_btn.setProperty("glyph", "minus")
        zoom_out_btn.setAccessibleName("缩小")
        zoom_out_btn.setFixedSize(32, 30)
        zoom_out_btn.setToolTip("缩小")
        zoom_out_btn.clicked.connect(self.zoom_out)
        toolbar_layout.addWidget(zoom_out_btn)

        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(1, 1000)
        self.zoom_slider.setValue(100)
        self.zoom_slider.setMaximumWidth(150)
        self.zoom_slider.valueChanged.connect(self._on_zoom_slider_changed)
        self.zoom_slider.installEventFilter(self._wheel_blocker)
        toolbar_layout.addWidget(self.zoom_slider)

        zoom_in_btn = QPushButton()
        zoom_in_btn.setProperty("glyph", "plus")
        zoom_in_btn.setAccessibleName("放大")
        zoom_in_btn.setFixedSize(32, 30)
        zoom_in_btn.setToolTip("放大")
        zoom_in_btn.clicked.connect(self.zoom_in)
        toolbar_layout.addWidget(zoom_in_btn)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(
            self.zoom_label.fontMetrics().horizontalAdvance("1000.0%") + 4
        )
        toolbar_layout.addWidget(self.zoom_label)

        toolbar_layout.addStretch()

        # 适应窗口按钮
        fit_btn = QPushButton("适应窗口")
        fit_btn.setProperty("glyph", "fit")
        fit_btn.clicked.connect(self.fit_to_view)
        toolbar_layout.addWidget(fit_btn)

        # 实际大小按钮
        actual_btn = QPushButton("1:1")
        actual_btn.setToolTip("实际大小")
        actual_btn.clicked.connect(self.actual_size)
        toolbar_layout.addWidget(actual_btn)

        self.zoom_bar = toolbar
        toolbar.setEnabled(False)
        layout.addWidget(toolbar)

        # 连接信号
        self.image_label.zoom_changed.connect(self._on_zoom_changed)

    def set_image(self, image: np.ndarray, alpha=None):
        """设置图像"""
        self.image_label.set_image(image, alpha)
        self.zoom_bar.setEnabled(True)

    def set_compare_mode(
        self,
        original: np.ndarray | None,
        processed: np.ndarray | None,
        alpha=None,
    ):
        """设置对比模式"""
        self.image_label.set_compare_mode(original, processed, alpha)

    def zoom_in(self):
        """放大"""
        self.image_label.zoom_in()

    def zoom_out(self):
        """缩小"""
        self.image_label.zoom_out()

    def fit_to_view(self):
        """适应窗口"""
        self.image_label.fit_to_view()

    def actual_size(self):
        """实际大小"""
        self.image_label.set_zoom(1.0)

    def _on_zoom_slider_changed(self, value: int):
        """缩放滑块改变"""
        zoom = value / 100.0
        self.image_label.set_zoom(zoom)

    def _on_zoom_changed(self, zoom: float):
        """缩放改变回调"""
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(zoom * 100))
        self.zoom_slider.blockSignals(False)
        self.zoom_label.setText(f"{zoom * 100:.1f}%")
