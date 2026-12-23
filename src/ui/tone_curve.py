"""Interactive master curve with a histogram of the current preview."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..ai.tone import IDENTITY, MAX_POINTS, auto_curve, histograms, validate_curve
from .style_sheet import colors as theme_colors
from .ui_utils import WheelBlocker


class CurveGraph(QWidget):
    edited = Signal()
    selection_changed = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(136)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("RGB 主曲线")
        self.setCursor(Qt.CrossCursor)
        self.setToolTip(
            "点击添加，拖动调整，右键或 Delete 删除中间点。\n"
            "Page Up / Page Down 选择点，方向键微调，Shift 加速。"
        )
        self._points = IDENTITY.copy()
        self._selected = 0
        self._drag = False
        self.counts = None
        self.show_rgb = False

    def curve(self):
        return None if self._points == IDENTITY else self._points.copy()

    def set_curve(self, points, *, notify=False):
        points = validate_curve(points) if points is not None else IDENTITY.copy()
        if points != self._points:
            self._points = points
            self._drag = False
            self._select(min(1, len(points) - 1))
            if notify:
                self.edited.emit()

    def _select(self, index):
        self._selected = index
        self.selection_changed.emit(*self._points[index])
        self.update()

    def _plot(self):
        return QRectF(self.rect()).adjusted(10, 10, -10, -10)

    def _location(self, x, y):
        rect = self._plot()
        return QPointF(
            rect.left() + x * rect.width() / 255,
            rect.bottom() - y * rect.height() / 255,
        )

    def _value(self, pos):
        rect = self._plot()
        x = round(255 * (pos.x() - rect.left()) / max(1, rect.width()))
        y = round(255 * (rect.bottom() - pos.y()) / max(1, rect.height()))
        return max(0, min(x, 255)), max(0, min(y, 255))

    def paintEvent(self, event):
        plot = self._plot()
        palette = theme_colors(self)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setBrush(QColor(palette["plot"]))
            painter.setPen(
                QColor(palette["accent"] if self.hasFocus() else palette["line"])
            )
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 5, 5)
            painter.setPen(QColor(palette["grid"]))
            for i in range(5):
                t = 255 * i / 4
                painter.drawLine(self._location(t, 0), self._location(t, 255))
                painter.drawLine(self._location(0, t), self._location(255, t))
            if self.counts is not None:
                channels = self.counts[1:] if self.show_rgb else self.counts[:1]
                colors = (
                    ["#f26677", "#5fdb94", "#648cff"]
                    if self.show_rgb
                    else [palette["histogram"]]
                )
                scale = np.sqrt(max(1, channels.max()))
                painter.setPen(Qt.NoPen)
                for bins, color in zip(channels, colors):
                    fill = QColor(color)
                    fill.setAlpha(115)
                    painter.setBrush(fill)
                    heights = np.sqrt(bins) / scale * (plot.height() - 1)
                    path = [
                        QPointF(plot.left() + i * plot.width() / 255, plot.bottom() - h)
                        for i, h in enumerate(heights)
                    ]
                    painter.drawPolygon(
                        QPolygonF([plot.bottomLeft(), *path, plot.bottomRight()])
                    )
            painter.setPen(QPen(QColor("#697989"), 1, Qt.DashLine))
            painter.drawLine(plot.bottomLeft(), plot.topRight())
            points = [self._location(*p) for p in self._points]
            painter.setPen(QPen(QColor(palette["accent"]), 2))
            painter.drawPolyline(QPolygonF(points))
            for i, point in enumerate(points):
                painter.setBrush(
                    QColor(
                        palette["accent"] if i == self._selected else palette["plot"]
                    )
                )
                painter.drawEllipse(point, 4, 4)

    def _move(self, x, y):
        index = self._selected
        if index == 0 or index == len(self._points) - 1:
            x = self._points[index][0]
        else:
            lower = self._points[index - 1][0] + 1
            upper = self._points[index + 1][0] - 1
            x = max(lower, min(x, upper))
        point = (x, max(0, min(255, y)))
        if point != self._points[index]:
            self._points[index] = point
            self._select(index)
            self.edited.emit()

    def _remove(self):
        if 0 < self._selected < len(self._points) - 1:
            self._points.pop(self._selected)
            self._drag = False
            self._select(self._selected - 1)
            self.edited.emit()

    def mousePressEvent(self, event):
        if event.button() not in (Qt.LeftButton, Qt.RightButton):
            return
        pos = event.position()
        distances = [(self._location(*p) - pos).manhattanLength() for p in self._points]
        if min(distances) <= 12:
            self._select(distances.index(min(distances)))
            if event.button() == Qt.RightButton:
                self._remove()
                return
        elif event.button() == Qt.LeftButton:
            x, y = self._value(pos)
            xs = [p[0] for p in self._points]
            if x in xs:
                self._select(xs.index(x))
                self._move(x, y)
            elif len(xs) < MAX_POINTS:
                index = next(i for i, value in enumerate(xs) if value > x)
                self._points.insert(index, (x, y))
                self._select(index)
                self.edited.emit()
            else:
                return
        self._drag = event.button() == Qt.LeftButton

    def mouseMoveEvent(self, event):
        if self._drag and event.buttons() & Qt.LeftButton:
            self._move(*self._value(event.position()))

    def mouseReleaseEvent(self, event):
        self._drag = False

    def keyPressEvent(self, event):
        key = event.key()
        directions = {
            Qt.Key_Left: (-1, 0),
            Qt.Key_Right: (1, 0),
            Qt.Key_Up: (0, 1),
            Qt.Key_Down: (0, -1),
        }
        if key in directions:
            x, y = self._points[self._selected]
            step = 10 if event.modifiers() & Qt.ShiftModifier else 1
            dx, dy = directions[key]
            self._move(x + step * dx, y + step * dy)
        elif key in (Qt.Key_Delete, Qt.Key_Backspace):
            self._remove()
        elif key in (Qt.Key_PageUp, Qt.Key_PageDown):
            self._select(
                (self._selected + (1 if key == Qt.Key_PageDown else -1))
                % len(self._points)
            )
        else:
            super().keyPressEvent(event)


class ToneCurvePanel(QGroupBox):
    def __init__(self):
        super().__init__("曲线与直方图")
        self.graph = CurveGraph()
        layout = QVBoxLayout(self)
        self.setStyleSheet(
            "QPushButton {padding: 5px 7px;} QComboBox {padding-left: 4px;}"
        )
        controls = QHBoxLayout()
        controls.setSpacing(4)
        self.mode = QComboBox()
        self.mode.addItems(["亮度", "RGB"])
        self._wheel_blocker = WheelBlocker(self)
        self.mode.installEventFilter(self._wheel_blocker)
        self.mode.currentIndexChanged.connect(self._change_mode)
        controls.addWidget(self.mode)
        controls.addStretch()
        self.auto_button = QPushButton("自动")
        self.auto_button.setToolTip("根据原图亮度估算黑白场，替换当前曲线")
        self.auto_button.clicked.connect(self._auto)
        self.auto_button.setEnabled(False)
        controls.addWidget(self.auto_button)
        s_curve = QPushButton("S 形")
        s_curve.clicked.connect(
            lambda: self.graph.set_curve(
                [(0, 0), (64, 48), (192, 208), (255, 255)], notify=True
            )
        )
        controls.addWidget(s_curve)
        reset = QPushButton("重置曲线")
        reset.clicked.connect(lambda: self.graph.set_curve(None, notify=True))
        controls.addWidget(reset)
        layout.addLayout(controls)
        layout.addWidget(self.graph)
        info = QHBoxLayout()
        self.position = QLabel("输入 0 → 输出 0")
        self.clipping = QLabel()
        self.clipping.setToolTip("当前效果中亮度等于 0 或 255 的采样占比")
        self.graph.selection_changed.connect(self._position)
        self.position.setObjectName("hint")
        self.clipping.setObjectName("hint")
        info.addWidget(self.position)
        info.addStretch()
        info.addWidget(self.clipping)
        layout.addLayout(info)
        self._original_counts = None

    def _position(self, x, y):
        self.position.setText(f"输入 {x} → 输出 {y}")

    def _change_mode(self, index):
        self.graph.show_rgb = bool(index)
        self.graph.update()

    def _auto(self):
        self.graph.set_curve(auto_curve(self._original_counts[0]), notify=True)

    def set_image(self, image, *, original=False, alpha=None):
        counts = histograms(image, alpha)
        if original:
            self._original_counts = counts
            self.auto_button.setEnabled(auto_curve(counts[0]) is not None)
        self.graph.counts = counts
        bins = counts[0]
        total = int(bins.sum())
        self.clipping.setText(
            f"纯黑 {bins[0] / total:.1%}   纯白 {bins[-1] / total:.1%}"
            if total
            else "无可见采样像素"
        )
        self.graph.update()
