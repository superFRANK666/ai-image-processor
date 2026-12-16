"""Zoomable, resolution-independent brush for editing the selected subject."""

import cv2
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

from ..ai.cutout import Stroke


class MaskCanvas(QWidget):
    painted = Signal(object)
    zoom_changed = Signal(float)

    def __init__(self, shape):
        super().__init__()
        self.setMinimumSize(320, 260)
        self.setMouseTracking(True)
        self.setAccessibleName("修整主体选区")
        self.setToolTip("左键涂抹，右键临时擦除，滚轮缩放，中键平移")
        self.setCursor(Qt.CrossCursor)
        self.h, self.w = shape
        self.add = True
        self.radius = 10
        self._zoom = 1
        self._pan = QPointF()
        self._moving = None
        self._cursor = None
        self._points = []
        self._drawing = None
        self._frame = None
        self._crop = None
        self.checker = QPixmap(24, 24)
        self.checker.fill(QColor("#373f4a"))
        with QPainter(self.checker) as painter:
            for offset in (0, 12):
                painter.fillRect(offset, offset, 12, 12, QColor("#485361"))

    def display(self, frame, crop):
        if frame.ndim == 2:
            fmt = QImage.Format_Grayscale8
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGBA)
            fmt = QImage.Format_RGBA8888
        else:
            fmt = QImage.Format_BGR888
        h, w = frame.shape[:2]
        self._frame = QImage(frame.data, w, h, frame.strides[0], fmt).copy()
        self._crop = crop
        self.update()

    def _target(self):
        scale = (
            min((self.width() - 16) / self.w, (self.height() - 16) / self.h)
            * self._zoom
        )
        width, height = self.w * scale, self.h * scale
        mx = max(0, (width - self.width()) / 2 + 8)
        my = max(0, (height - self.height()) / 2 + 8)
        self._pan = QPointF(
            max(-mx, min(mx, self._pan.x())), max(-my, min(my, self._pan.y()))
        )
        rect = QRectF(0, 0, width, height)
        rect.moveCenter(QRectF(self.rect()).center() + self._pan)
        return rect

    def _position(self, point):
        rect = self._target()
        x = int((point.x() - rect.left()) * self.w / rect.width())
        y = int((point.y() - rect.top()) * self.h / rect.height())
        return max(0, min(self.w - 1, x)), max(0, min(self.h - 1, y))

    def fit(self):
        self._zoom = 1
        self._pan = QPointF()
        self.zoom_changed.emit(self._zoom)
        self.update()

    def wheelEvent(self, event):
        if self._drawing is not None or not event.angleDelta().y():
            return
        anchor = event.position()
        old = self._target()
        new_zoom = max(
            1, min(12, self._zoom * (1.25 if event.angleDelta().y() > 0 else 0.8))
        )
        self._pan += (anchor - old.center()) * (1 - new_zoom / self._zoom)
        self._zoom = new_zoom
        self.zoom_changed.emit(new_zoom)
        self.update()
        event.accept()

    def mousePressEvent(self, event):
        if not self._target().contains(event.position()) or self._drawing is not None:
            return
        if event.button() == Qt.MiddleButton:
            self._moving = event.position()
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() in (Qt.LeftButton, Qt.RightButton):
            self._drawing = event.button()
            self._points = [self._position(event.position())]
        self._cursor = event.position()
        self.update()

    def _append(self, position):
        point = self._position(position)
        if point != self._points[-1]:
            self._points.append(point)

    def mouseMoveEvent(self, event):
        self._cursor = event.position()
        if self._moving is not None:
            self._pan += event.position() - self._moving
            self._moving = event.position()
        elif self._drawing is not None:
            self._append(event.position())
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._moving = None
            self.setCursor(Qt.CrossCursor)
        elif event.button() == self._drawing:
            self._append(event.position())
            stroke = Stroke(
                tuple(self._points),
                self.radius,
                self.add and self._drawing == Qt.LeftButton,
            )
            self._drawing = None
            self._points = []
            self.painted.emit(stroke)
        self.update()

    def leaveEvent(self, event):
        self._cursor = None
        self.update()

    def paintEvent(self, event):
        target = self._target()
        scale = target.width() / self.w
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor("#161a20"))
            painter.setClipRect(target)
            painter.drawTiledPixmap(
                target.toAlignedRect().intersected(self.rect()), self.checker
            )
            if self._frame is not None:
                painter.setRenderHint(QPainter.SmoothPixmapTransform)
                painter.drawImage(target, self._frame)
            if self._crop:
                x, y, w, h = self._crop
                rect = QRectF(
                    target.left() + x * target.width(),
                    target.top() + y * target.height(),
                    w * target.width(),
                    h * target.height(),
                )
                path = QPainterPath()
                path.addRect(target)
                path.addRect(rect)
                painter.fillPath(path, QColor(0, 0, 0, 145))
                painter.setPen(QPen(QColor("#f3f6ff"), 1, Qt.DashLine))
                painter.drawRect(rect)
            painter.setRenderHint(QPainter.Antialiasing)
            radius = max(1, self.radius * scale)
            color = QColor(
                "#66e3b1" if self.add and self._drawing != Qt.RightButton else "#ff967d"
            )
            if self._points:
                points = [
                    target.topLeft() + QPointF(x + 0.5, y + 0.5) * scale
                    for x, y in self._points
                ]
                color.setAlpha(145)
                painter.setPen(
                    QPen(color, radius * 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                )
                if len(points) == 1:
                    painter.drawPoint(points[0])
                else:
                    painter.drawPolyline(QPolygonF(points))
            if self._cursor is not None and self._moving is None:
                color.setAlpha(255)
                painter.setPen(QPen(QColor("#1d2229"), 3))
                painter.drawEllipse(self._cursor, radius, radius)
                painter.setPen(QPen(color, 1.5))
                painter.drawEllipse(self._cursor, radius, radius)
