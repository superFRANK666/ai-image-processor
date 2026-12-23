"""Small Qt utilities shared across editing surfaces."""

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QStylePainter


class ElidedLabel(QLabel):
    """Keep the complete plain text for accessibility and elide only when painting."""

    def __init__(self, text=""):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def clear(self):
        self.setText("")

    def paintEvent(self, event):
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideMiddle, rect.width())
        if text == self.text():
            return super().paintEvent(event)
        with QStylePainter(self) as painter:
            painter.drawItemText(
                rect,
                self.alignment(),
                self.palette(),
                self.isEnabled(),
                text,
                self.foregroundRole(),
            )


class WheelBlocker(QObject):
    """Keep scrolling long panels from inadvertently changing a control."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel:
            return True
        return super().eventFilter(obj, event)


def checkerboard():
    tile = QPixmap(24, 24)
    tile.fill(QColor("#373f4a"))
    with QPainter(tile) as painter:
        for offset in (0, 12):
            painter.fillRect(offset, offset, 12, 12, QColor("#485361"))
    return tile


def display_image(array, alpha=None):
    """Own the Qt buffer and pack BGR + optional alpha without a second large RGBA copy."""
    h, w = array.shape[:2]
    if alpha is not None or (array.ndim == 3 and array.shape[2] == 4):
        image = QImage(w, h, QImage.Format_RGBA8888)
        if image.isNull():
            raise MemoryError("无法为透明图片分配预览空间")
        pixels = np.ndarray(
            (h, w, 4),
            np.uint8,
            buffer=image.bits(),
            strides=(image.bytesPerLine(), 4, 1),
        )
        if alpha is None:
            cv2.cvtColor(array, cv2.COLOR_BGRA2RGBA, dst=pixels)
        else:
            cv2.cvtColor(array, cv2.COLOR_BGR2RGBA, dst=pixels)
            pixels[..., 3] = alpha
        return image
    data = np.ascontiguousarray(array)
    fmt = QImage.Format_Grayscale8 if data.ndim == 2 else QImage.Format_BGR888
    return QImage(data.data, w, h, data.strides[0], fmt).copy()
