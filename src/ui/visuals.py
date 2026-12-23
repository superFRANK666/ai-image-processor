"""Scalable line icons and short, interaction-driven transitions."""

from functools import lru_cache

from PySide6.QtCore import QEasingCurve, QRectF, QSize, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QToolButton

from ..core.runtime import low_memory
from .style_sheet import DARK, LIGHT, colors

PATHS = {
    "grade": "M3 6h4m4 0h10M3 12h11m4 0h3M3 18h4m4 0h10 M11 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0M18 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0M11 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
    "subject": "M3 8V4h5m8 0h5v4M3 16v4h5m8 0h5v-4M15 9a3 3 0 1 1-6 0 3 3 0 1 1 6 0M7 18c0-6 10-6 10 0",
    "cube": "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5",
    "grid": "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    "open": "M3 18V5h6l3 3h7v3M3 19l2.5-8H22l-3 8z",
    "save": "M4 3h13l4 4v14H3V3zM8 3v6h8V3M7 21v-7h10v7",
    "batch": "M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5",
    "undo": "M9 5 3 11l6 6M3 11h11q7 0 7 8",
    "redo": "M15 5l6 6-6 6m6-6H10q-7 0-7 8",
    "history": "M3 5v6h6M3 11a9 9 0 1 1 2 7M12 7v5l4 2",
    "reset": "M3 11a9 9 0 1 1 2 7M3 5v6h6",
    "compare": "M12 2v20M9 5H3v14h6M15 5h6v14h-6M17 8v8",
    "export": "M12 3v12M7 8l5-5 5 5M4 14v6h16v-6",
    "sun": "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1.5 1.5m13 13L20 20M4 20l1.5-1.5m13-13L20 4",
    "moon": "M21 14A9 9 0 0 1 10 3a9.2 9.2 0 1 0 11 11z",
    "fit": "M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5M7 9h10v6H7z",
    "image": "M3 4h18v16H3zM3 17l5-5 4 4 4-6 5 7M11 9a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0",
    "spark": "M10 4q0 8 8 8-8 0-8 9 0-9-8-9 8 0 8-8zM19 2v6m-3-3h6M18 17v4m-2-2h4",
    "search": "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M15 15l6 6",
    "folder": "M4 9V4h6l2 3h8v13H4zM9 14h6m-3-3v6",
    "pause": "M7 4v16M17 4v16",
    "play": "M6 3l14 9-14 9z",
    "stop": "M5 5h14v14H5z",
    "panel": "M3 4h18v16H3zM15 4v16M9 9l-3 3 3 3",
    "down": "M5 9l7 7 7-7",
    "up": "M5 15l7-7 7 7",
    "plus": "M12 5v14M5 12h14",
    "minus": "M5 12h14",
    "refresh": "M21 4v6h-6M3 20v-6h6M21 10A9 9 0 0 0 5 6M3 14a9 9 0 0 0 16 4",
}


def svg_pixmap(body, width, height):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">{body}</svg>'
    pixmap = QPixmap(width * 2, height * 2)
    pixmap.fill(Qt.transparent)
    with QPainter(pixmap) as painter:
        QSvgRenderer(svg.encode()).render(painter)
    pixmap.setDevicePixelRatio(2)
    return pixmap


@lru_cache(maxsize=96)
def icon(name, light=False, primary=False):
    palette = LIGHT if light else DARK
    result = QIcon()
    for mode, state, color in (
        (QIcon.Normal, QIcon.Off, "white" if primary else palette["soft"]),
        (QIcon.Normal, QIcon.On, palette["accent"]),
        (QIcon.Disabled, QIcon.Off, palette["dim"]),
    ):
        glyph = "pause" if state == QIcon.On and name == "play" else name
        path = f'<path d="{PATHS[glyph]}" stroke="{color}" fill="none" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
        result.addPixmap(svg_pixmap(path, 24, 24), mode, state)
    return result


def mark():
    blades = "".join(
        f'<path transform="rotate({n * 60} 16 16)" d="M16 1L29 8.5H15L10 17Z" fill="{color}"/>'
        for n, color in enumerate(
            ("#c1a7ff", "#947aff", "#7256ec", "#8c7cff", "#8bbbbf", "#77e3ce")
        )
    )
    return svg_pixmap(blades, 32, 32)


def motion(widget):
    return not low_memory() and not widget.window().property("reduceMotion")


class RailButton(QToolButton):
    """Only animate a small indicator when a workspace is activated."""

    def __init__(self, title, name):
        super().__init__()
        self.setObjectName("nav")
        self.setText(title)
        self.setAccessibleName(title)
        self.setProperty("glyph", name)
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setIconSize(QSize(22, 22))
        self.setFixedSize(78, 66)
        self.setCursor(Qt.PointingHandCursor)
        self.setCheckable(True)
        self.transition = QVariantAnimation(self)
        self.transition.setDuration(175)
        self.transition.setEasingCurve(QEasingCurve.OutCubic)
        self.transition.setStartValue(0.0)
        self.transition.setEndValue(1.0)
        self.transition.valueChanged.connect(lambda _: self.update())
        self.toggled.connect(self._activate)

    def _activate(self, checked):
        self.transition.stop()
        if checked and motion(self) and self.isVisible():
            self.transition.start()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.isChecked():
            fraction = (
                self.transition.currentValue()
                if self.transition.state() == QVariantAnimation.Running
                else 1
            )
            with QPainter(self) as painter:
                painter.setRenderHint(QPainter.Antialiasing)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(colors(self)["accent"]))
                painter.drawRoundedRect(
                    QRectF(1, 33 - 13 * fraction, 3, 26 * fraction), 1.5, 1.5
                )


@lru_cache(maxsize=1)
def landscape():
    """An original miniature print for the drop target."""
    return svg_pixmap(
        """
    <defs>
      <linearGradient id="sky" x2="0" y2="1">
        <stop stop-color="#514ab1"/><stop offset=".44" stop-color="#ba88eb"/>
        <stop offset=".78" stop-color="#ffb1a2"/><stop offset="1" stop-color="#ffda97"/>
      </linearGradient>
      <linearGradient id="water" x2="0" y2="1">
        <stop stop-color="#ac9ef9"/><stop offset="1" stop-color="#4b48b5"/>
      </linearGradient>
    </defs>
    <g transform="rotate(-13 125 77)">
      <rect x="33" y="21" width="157" height="109" rx="11" fill="#474793" stroke="#8586dd"/>
      <path d="M34 106L77 60l25 28 19-14 43 44H34" fill="#7a72d9"/>
    </g>
    <g transform="rotate(13 125 77)">
      <rect x="60" y="21" width="157" height="109" rx="11" fill="#6862c6" stroke="#a799fd"/>
      <path d="M120 115l63-52 34 28v28h-97" fill="#433c91"/>
    </g>
    <rect x="44" y="21" width="162" height="114" rx="11" fill="#eee9ff"/>
    <rect x="49" y="26" width="152" height="104" rx="7" fill="url(#sky)"/>
    <circle cx="146" cy="71" r="22" fill="#ffd9b7" opacity=".22"/>
    <circle cx="146" cy="71" r="15" fill="#ffe7bf"/>
    <path d="M49 77l21-7 12-15 20 18 11-6 26 22 34-15 28 5v29H49" fill="#8774ca"/>
    <path d="M49 68l27 15 11-3 25 12 11-4 17 7 13-5 24-19 10 4 14-15v46H49" fill="#5349ae"/>
    <path d="M49 94h152v29a7 7 0 0 1-7 7H56a7 7 0 0 1-7-7z" fill="url(#water)"/>
    <path d="M121 96h46m-35 4h24m-16 4h18m-23 5h14m-6 5h9" stroke="#ffccd0" stroke-width="1.6" stroke-linecap="round"/>
    <path d="M49 85l21 8 20 5 22 13-30 1 17 4 22 14H56q-7 0-7-7zm152-5-24 13-15 7 39 3zm0 34-15-2-33 18h41q7 0 7-7" fill="#252763"/>
    <path d="M57 103l7-29 7 29zm15 3 6-20 6 20zm116 14 5-18 5 18z" fill="#252763"/>
    <path d="M95 44l5 3 5-4m1 9 4 2 4-3" stroke="#514295" stroke-width="1.6" fill="none"/>
    <path d="M219 7q0 14 13 14-13 0-13 14 0-14-13-14 13 0 13-14" fill="#b49aff"/>
    <path d="M20 89q0 9 9 9-9 0-9 9 0-9-9-9 9 0 9-9" fill="#69daca"/>
    """,
        250,
        154,
    )


def draw_studio(widget, angle, busy):
    """Project the faces and guide lines of a small isometric mesh."""
    from math import cos, pi, sin

    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPen, QPolygonF, QRadialGradient

    palette = colors(widget)
    c, s = cos(angle), sin(angle)

    def project(x, y, z):
        return QPointF(44 * (c * x - s * z), 21 * (s * x + c * z) - 39 * y)

    with QPainter(widget) as painter:
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(widget.rect(), QColor(palette["canvas"]))
        painter.translate(widget.rect().center().x(), widget.rect().center().y() - 20)
        glow = QRadialGradient(0, 0, 165)
        glow.setColorAt(0, QColor(135, 98, 244, 52))
        glow.setColorAt(1, QColor(135, 98, 244, 0))
        painter.fillRect(QRectF(-165, -165, 330, 330), glow)
        painter.setPen(QPen(QColor(palette["edge"]), 1))
        painter.drawEllipse(QRectF(-111, 39, 222, 65))
        painter.drawEllipse(QRectF(-93, 46, 186, 51))
        for i in range(4):
            rotation = i * pi / 2
            if sin(rotation + angle) <= 0:
                continue
            x, z = cos(rotation), sin(rotation)
            face = [
                project(x - u * z, v, z + u * x)
                for u, v in ((-1, 1), (1, 1), (1, -1), (-1, -1))
            ]
            painter.setBrush(QColor(("#8260e6", "#6142c9", "#7863ec", "#5544c7")[i]))
            painter.setPen(QPen(QColor("#cdbfff"), 1.2))
            painter.drawPolygon(QPolygonF(face))
            painter.setPen(QPen(QColor(236, 231, 255, 65), 1))
            for j in (-0.5, 0, 0.5):
                painter.drawLine(
                    project(x - j * z, 1, z + j * x), project(x - j * z, -1, z + j * x)
                )
                painter.drawLine(project(x - z, j, z + x), project(x + z, j, z - x))
        painter.setPen(QPen(QColor("#d8caff"), 1.2))
        painter.setBrush(QColor("#a995ff"))
        painter.drawPolygon(
            QPolygonF(
                [project(x, 1, z) for x, z in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
            )
        )
        painter.setPen(QColor(palette["soft"]))
        painter.drawText(
            QRectF(-134, 125, 268, 22),
            Qt.AlignCenter,
            "正在生成 3D 预览…" if busy else "生成模型后，在这里预览",
        )
