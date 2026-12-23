"""Subject tools share the editor's clipped, zoomable image surface."""

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygon

from .image_viewer import ImageLabel


class SelectionCanvas(ImageLabel):
    clicked = Signal(int, int)
    box_selected = Signal(int, int, int, int)
    path_selected = Signal(list)

    def __init__(self):
        super().__init__()
        self.selecting = False
        self.opacity = 0.5
        self.tint = QColor("#458aff")
        self._mask = self._overlay = None
        self._drag_threshold = 10
        self.set_selection_mode("point")

    def set_opacity(self, percent):
        self.opacity = percent / 100
        self.update()

    def set_tint(self, color):
        self.tint = QColor(color)
        if self._overlay is not None:
            r, g, b, _ = self.tint.getRgb()
            self._overlay.setColorTable([QColor(r, g, b, n).rgba() for n in range(256)])
            self.update()

    def set_mask(self, mask):
        self._mask = mask
        self._overlay = None
        if mask is not None:
            self._mask_buffer = np.ascontiguousarray(mask)
            h, w = mask.shape
            self._overlay = QImage(
                self._mask_buffer.data, w, h, w, QImage.Format_Indexed8
            )
            self.set_tint(self.tint)
        else:
            self._mask_buffer = None
        self.update()

    def set_selecting(self, active):
        self.selecting = active
        self.set_selection_mode(self._selection_mode)
        self.setToolTip(
            "左键选择主体，滚轮缩放，中键平移"
            if active
            else "滚轮缩放，拖动平移。对比时左键移动分界线，中键平移"
        )
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._dropping or not self.selecting or self._image is None:
            return
        target = self._target()
        with QPainter(self) as painter:
            painter.setClipRect(target)
            if self._overlay is not None:
                painter.setOpacity(self.opacity)
                painter.drawImage(target, self._overlay)
                painter.setOpacity(1.0)
            painter.setPen(QPen(QColor("#49edaf"), 2))
            if self._drawing_box and self._box_end:
                painter.drawRect(
                    QRect(QPoint(*self._press_pos), self._cursor).normalized()
                )
            if self._drawing_path:
                painter.drawPolyline(
                    QPolygon([QPoint(*pt) for pt in self._path_points])
                )

    def _screen_to_image_coords(self, x, y):
        rect = self._target()
        w, h = self._image.width(), self._image.height()
        return (
            max(0, min(w - 1, (x - rect.x()) * w // rect.width())),
            max(0, min(h - 1, (y - rect.y()) * h // rect.height())),
        )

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

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if not self.selecting or event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        if self._image is None:
            return

        pos = event.position().toPoint()
        if not self._target().contains(pos):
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
            return super().mouseMoveEvent(event)
        self._cursor = event.position().toPoint()

        screen_x, screen_y = event.position().toPoint().toTuple()

        # 框选模式：更新框选区域
        if self._selection_mode == "box" and self._drawing_box:
            img_x, img_y = self._screen_to_image_coords(screen_x, screen_y)
            self._box_end = (img_x, img_y)
            self._is_dragging = True
            self.update()
            event.accept()

        # 划线模式：记录路径点
        elif self._selection_mode == "path" and self._drawing_path:
            img_x, img_y = self._screen_to_image_coords(screen_x, screen_y)
            # 避免点太密集，保持一定间距
            if len(self._path_points) == 0 or (
                abs(screen_x - self._path_points[-1][0]) > 3
                or abs(screen_y - self._path_points[-1][1]) > 3
            ):
                self._path_points.append((screen_x, screen_y))
                self._path_img_points.append((img_x, img_y))
                self._is_dragging = True
                self.update()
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
            return super().mouseReleaseEvent(event)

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

            self.update()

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
            self.update()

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
