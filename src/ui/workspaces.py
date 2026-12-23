"""Coordinate the shared canvas, studio preview and full-width library."""

from enum import IntEnum

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .agi_camera_panel import AGICameraPanel
from .color_grading_panel import ColorGradingPanel
from .image_library_panel import ImageLibraryPanel
from .image_viewer import ImageViewer
from .visuals import RailButton


class Workspace(IntEnum):
    GRADE = 0
    SUBJECT = 1
    STUDIO = 2
    LIBRARY = 3


class Workspaces(QWidget):
    def __init__(self):
        super().__init__()
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.navigation = rail = QWidget()
        self.setObjectName("workspaces")
        rail.setObjectName("rail")
        rail.setFixedWidth(94)
        buttons = QVBoxLayout(rail)
        buttons.setContentsMargins(8, 15, 8, 10)
        buttons.setSpacing(7)
        self.nav = QButtonGroup(self)
        main_layout.addWidget(rail)
        self.splitter = splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        main_layout.addWidget(splitter, 1)

        self.agi_panel = camera = AGICameraPanel()
        self.image_viewer = ImageViewer(camera.image_view)
        self.stage = QStackedWidget()
        self.stage.addWidget(self.image_viewer)
        self.stage.addWidget(camera.preview)
        splitter.addWidget(self.stage)

        def scroll(widget):
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(widget)
            return area

        self.tabs = QStackedWidget()
        self.color_panel = ColorGradingPanel()
        self.subject_scroll = scroll(camera.subject)
        self.agi_scroll = scroll(camera)
        self.library_panel = ImageLibraryPanel()
        for title, page in (
            ("调色", self.color_panel),
            ("主体与背景", self.subject_scroll),
            ("3D 创作", self.agi_scroll),
            ("图库", self.library_panel),
        ):
            index = self.tabs.addWidget(page)
            button = RailButton(title, ("grade", "subject", "cube", "grid")[index])
            self.nav.addButton(button, index)
            buttons.addWidget(button)
        buttons.addStretch()
        self.theme_button = QToolButton()
        self.collapse_button = QToolButton()
        for utility in (self.collapse_button, self.theme_button):
            utility.setObjectName("utility")
            utility.setFixedSize(38, 38)
            buttons.addWidget(utility, 0, Qt.AlignCenter)
        self.collapse_button.setProperty("glyph", "panel")
        self.collapse_button.setToolTip("切换参数面板  Ctrl+Alt+2")
        self.collapse_button.setAccessibleName("切换参数面板")
        splitter.addWidget(self.tabs)
        self.nav.idClicked.connect(self.tabs.setCurrentIndex)
        self.tabs.currentChanged.connect(self._workspace)
        self._panel_width = 360
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.splitterMoved.connect(self._remember_width)
        self._workspace(0)

    def _remember_width(self):
        if self.tabs.currentIndex() != Workspace.LIBRARY and self.tabs.isVisible():
            self._panel_width = self.tabs.width()

    def _minimum_panel_width(self):
        # Native styles have different control minimums and scrollbar extents.
        # Reserve space before showing a page so switching tools keeps the canvas stable.
        minimum = 340
        margins = self.color_panel.layout().contentsMargins()
        for area in (self.color_panel.parameters, self.subject_scroll, self.agi_scroll):
            area.ensurePolished()
            content = area.widget()
            width = max(content.minimumWidth(), content.minimumSizeHint().width())
            width += 2 * area.frameWidth() + area.verticalScrollBar().sizeHint().width()
            if area is self.color_panel.parameters:
                width += margins.left() + margins.right()
            minimum = max(minimum, width)
        return min(minimum, 560)

    def sync_panel_width(self):
        library = self.tabs.currentIndex() == Workspace.LIBRARY
        self.tabs.setMinimumWidth(340 if library else self._minimum_panel_width())

    def showEvent(self, event):
        super().showEvent(event)
        self._workspace(self.tabs.currentIndex())

    def _workspace(self, index):
        library = index == Workspace.LIBRARY
        camera = self.agi_panel
        self.nav.button(index).setChecked(True)
        self.tabs.show()
        self.tabs.setMaximumWidth(16777215 if library else 560)
        self.sync_panel_width()
        self.stage.setVisible(not library)
        self.collapse_button.setVisible(not library)
        if not library:
            self.splitter.setSizes(
                [1, max(self.tabs.minimumWidth(), self._panel_width)]
            )
        self.stage.setCurrentIndex(int(index == Workspace.STUDIO))
        camera.image_view.set_selecting(index == Workspace.SUBJECT)
        if index != Workspace.STUDIO and camera.preview.is_playing():
            camera._scrub(camera.preview.index)
