"""Shared editor and dialog colors. The photo surround stays neutral in either theme."""

from pathlib import Path

DARK = dict(
    bg="#14161d",
    rail="#191b24",
    card="#1e212c",
    field="#151821",
    raised="#292d3b",
    line="#323644",
    edge="#41465a",
    text="#f1f2fa",
    soft="#bdc2d3",
    muted="#9ca4bc",
    dim="#757d93",
    accent="#b5a1ff",
    selected="#352e54",
    hover="#333749",
    primary="#7653ed",
    bright="#8967fc",
    good="#69d9b4",
    warn="#f5c278",
    bad="#ff938f",
    plot="#12151e",
    grid="#2e3343",
    histogram="#a296ff",
    canvas="#101116",
)
LIGHT = dict(
    bg="#eef0f6",
    rail="#f9faff",
    card="#ffffff",
    field="#f6f7fb",
    raised="#eff0f8",
    line="#dce0eb",
    edge="#c5c9dc",
    text="#202237",
    soft="#454c64",
    muted="#59637d",
    dim="#858ba1",
    accent="#6041c7",
    selected="#eae4ff",
    hover="#e4e7f3",
    primary="#6845db",
    bright="#5836c8",
    good="#11775b",
    warn="#956000",
    bad="#b83548",
    plot="#f7f8fc",
    grid="#e0e3f0",
    histogram="#715ad4",
    canvas="#e3e6ef",
)


def colors(widget):
    window = widget.window()
    while window.parentWidget() is not None:
        window = window.parentWidget().window()
    return LIGHT if window.property("light") else DARK


def role(widget, name):
    if widget.objectName() != name:
        widget.setObjectName(name)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()


def _style(c):
    sheet = """
    QWidget { color: @text; font-size: 13px; selection-background-color: @primary;
              selection-color: white; }
    QMainWindow, QDialog, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget,
    QSplitter, QWidget#workspaces { background: @bg; }
    QLabel, QCheckBox, QRadioButton { background: transparent; }
    QLabel#welcome {font-size: 22px; font-weight: 600; color: @text;}
    QLabel#empty {color: @muted; background: @card; border: 1px dashed @edge; border-radius: 12px; padding: 12px;}
    QLabel#preview {background: @canvas; color: @muted; border-radius: 8px;}
    QLabel#tile {border-radius: 9px; border: 2px solid @line; background: @card; }
    QLabel#tile:hover, QLabel#chosen {border-radius: 9px; border: 2px solid @accent; background: @selected;}
    QLabel#chosenName {color: @accent; font-weight: 600; font-size: 12px;}
    QGroupBox#subject {border: 0; border-radius: 0; padding: 35px 5px 5px;}
    QGroupBox#subject::title {top: 14px; left: 15px; font-size: 16px;}
    QGroupBox#prompt::title {color: @accent;}
    QGroupBox#prompt {background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 @selected,stop:1 @card);}
    QPushButton#resetGroup {color: @muted; border: 0; font-size: 12px; padding: 4px 8px;}
    QPushButton#resetGroup:hover {color: @accent;}
    QLabel#hint { color: @muted; font-size: 12px; }
    QLabel#success { color: @good; }
    QLabel#warning { color: @warn; }
    QLabel#failure { color: @bad; }
    QLabel#heading {font-size: 17px; font-weight: 600; color: @text;}
    QDoubleSpinBox#value {border: 1px solid transparent;font-size: 12px; color: @accent; background: @selected; border-radius: 5px;
                 padding: 3px 5px;}
    QDoubleSpinBox#value:focus {border-color: @accent; background: @field; color: @text;}
    QDoubleSpinBox#value:disabled {color: @dim; background: @raised;}
    QMenuBar, QMenu, QToolBar, QStatusBar, QWidget#rail, QFrame#zoomBar {background: @rail;}
    QMenuBar {padding: 2px 7px; border-bottom: 1px solid @line;}
    QMenuBar::item {padding: 5px 10px; border-radius: 5px; color: @soft;}
    QMenuBar::item:selected, QMenu::item:selected {background: @selected; color: @accent;}
    QMenu {border: 1px solid @edge; padding: 5px;}
    QMenu::item {padding: 7px 26px 7px 24px; border-radius: 5px;}
    QMenu::separator {height: 1px; margin: 4px 7px; background: @line;}
    QToolBar {border: 0; border-bottom: 1px solid @line; padding: 7px 10px; spacing: 4px;}
    QToolBar::separator {width: 1px; margin: 6px 5px; background: @line;}
    QToolButton, QPushButton {background: @raised; border: 1px solid @line; color: @text;
        border-radius: 7px; padding: 6px 10px;}
    QToolBar QToolButton, QToolButton#utility {background: transparent; border-color: transparent;
        padding: 7px 9px; color: @soft;}
    QToolButton:hover, QPushButton:hover, QToolBar QToolButton:hover, QToolButton#utility:hover
        {background: @hover; border-color: @edge; color: @text;}
    QToolButton:pressed, QPushButton:pressed {background: @field;}
    QToolButton:checked, QPushButton:checked, QToolBar QToolButton:checked
        {background: @selected; color: @accent; border-color: @accent;}
    QPushButton[primary="true"], QToolBar QToolButton#export {
        background: @primary; color: white; font-weight: 600; border-color: @primary;}
    QPushButton[primary="true"]:hover, QToolBar QToolButton#export:hover {background: @bright;}
    QPushButton[primary="true"]:pressed, QToolBar QToolButton#export:pressed {background: #5633b8;}
    QPushButton:focus, QToolButton:focus, QToolBar QToolButton:focus {border-color: @accent;}
    QPushButton:disabled, QToolButton:disabled, QToolBar QToolButton:disabled,
    QPushButton[primary="true"]:disabled, QToolBar QToolButton#export:disabled {
        color: @dim; background: @card; border-color: @line; }
    QToolBar QToolButton:disabled {background: transparent; border-color: transparent;}
    QMenu::item:disabled, QLineEdit:disabled, QComboBox:disabled, QCheckBox:disabled {color: @dim;}
    QToolButton::menu-indicator, QPushButton::menu-indicator {image: url("@icons/down.svg");
        subcontrol-position: center right; right: 5px; width: 10px; height: 8px;}
    QToolButton[popupMode="2"], QPushButton:has-menu {padding-right: 21px;}
    QToolBar QToolButton#export, QToolBar QToolButton#history {padding-right: 23px;}
    QStatusBar {border-top: 1px solid @line; color: @soft; padding: 3px 8px;}
    QStatusBar::item {border: none;}
    QStatusBar QLabel {color: @soft; font-size: 12px;}
    QFrame#zoomBar {border-top: 1px solid @line;}
    QFrame#zoomBar QPushButton {padding: 5px 8px; font-size: 12px;}
    QWidget#rail {border-right: 1px solid @line;}
    QToolButton#nav {border: 1px solid transparent; background: transparent; color: @muted;
                      font-size: 12px; padding: 4px; border-radius: 11px;}
    QToolButton#nav:hover {background: @raised; color: @text;}
    QToolButton#nav:checked {background: @selected; color: @accent; font-weight: 600;}
    QToolButton#nav:focus, QToolButton#utility:focus {border-color: @accent;}
    QGroupBox {background: @card; border: 1px solid @line; border-radius: 11px;
        padding: 26px 3px 3px; margin-top: 0; font-weight: 600;}
    QGroupBox::title {subcontrol-origin: margin; subcontrol-position: top left;
        left: 13px; top: 10px; color: @text; background: transparent;}
    QGroupBox#prompt {border-color: @edge;}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit, QPlainTextEdit {
        background: @field; border: 1px solid @edge; border-radius: 7px; padding: 6px 8px;
        color: @text; placeholder-text-color: @muted; }
    QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {border-color: @muted;}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
    QTextEdit:focus, QPlainTextEdit:focus {border-color: @accent;}
    QComboBox {padding-right: 22px;}
    QComboBox::drop-down {width: 21px; border: none;}
    QComboBox::down-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
        image: url("@icons/down.svg"); width: 11px; height: 8px;}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {image: url("@icons/up.svg"); width: 11px; height: 8px;}
    QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button,
    QDoubleSpinBox::down-button {width: 18px; border: none;}
    QAbstractItemView {background: @card; alternate-background-color: @field; border: 1px solid @line;
        selection-color: @text; selection-background-color: @selected; gridline-color: @line;}
    QComboBox QAbstractItemView {padding: 3px; outline: 0;}
    QHeaderView::section {background: @raised; color: @soft; font-weight: 600; padding: 7px; border: 0;}
    QTableView::item {padding: 4px;}
    QSlider {background: transparent;}
    QSlider::groove:horizontal {height: 4px; background: @edge; border-radius: 2px;}
    QSlider::sub-page:horizontal {background: @accent; border-radius: 2px;}
    QSlider::handle:horizontal {background: @card; border: 2px solid @accent; width: 10px;
                              margin: -5px 0; border-radius: 7px;}
    QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {background: @accent;}
    QSlider::sub-page:horizontal:disabled {background: @edge;}
    QSlider::handle:horizontal:disabled {border-color: @dim; background: @raised;}
    QCheckBox, QRadioButton {spacing: 6px;}
    QCheckBox::indicator {width: 15px; height: 15px; border: 1px solid @edge;
                           border-radius: 4px; background: @field;}
    QCheckBox::indicator:checked {background: @primary; border-color: @primary; image: url("@icons/check.svg");}
    QCheckBox::indicator:hover, QCheckBox::indicator:focus {border-color: @accent;}
    QScrollArea {border: 0;}
    QScrollBar {background: transparent; border: none; margin: 0;}
    QScrollBar:vertical {width: 9px;}
    QScrollBar:horizontal {height: 9px;}
    QScrollBar::handle {border-radius: 3px; background: @edge; min-height: 30px; min-width: 30px;}
    QScrollBar::handle:hover {background: @muted;}
    QScrollBar::add-line, QScrollBar::sub-line {height: 0; width: 0;}
    QScrollBar::add-page, QScrollBar::sub-page {background: transparent;}
    QSplitter::handle {background: @line; width: 2px;}
    QSplitter::handle:hover {background: @accent;}
    QProgressBar {background: @field; border: 1px solid @line; border-radius: 6px; color: @text;
                  text-align: center; min-height: 14px; font-size: 11px;}
    QProgressBar::chunk {background: @primary; border-radius: 5px;}
    QToolTip {background: @raised; border: 1px solid @edge; color: @text; padding: 5px;}
    """
    for key, value in c.items():
        sheet = sheet.replace("@" + key, value)
    return sheet.replace(
        "@icons", (Path(__file__).parent / "icons").resolve().as_posix()
    )


def get_dark_style():
    return _style(DARK)


def get_light_style():
    return _style(LIGHT)
