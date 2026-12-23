"""Interaction and preview guarantees for the editor's appearance controls."""

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QScrollArea

from src.ui.style_sheet import DARK, LIGHT, colors
from src.ui.workspaces import Workspace

from .gui import until


def test_theme_switch_and_native_preferences(app, editor, tmp_path):
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.IniFormat)
    editor.bind_preferences(settings)
    source = editor.current_image
    assert colors(editor) is DARK
    editor.workspaces.theme_button.click()
    assert colors(editor) is LIGHT
    editor.resize(900, 600)
    for index in Workspace:
        editor.workspaces.nav.button(index).click()
        app.processEvents()
        assert editor.tabs.currentIndex() == index
        assert not editor.workspaces.nav.button(index).icon().isNull()
        for area in editor.findChildren(QScrollArea):
            if area.isVisible():
                assert area.horizontalScrollBar().maximum() == 0, (
                    index,
                    type(area.widget()).__name__,
                    area.viewport().width(),
                    area.widget().minimumSizeHint().width(),
                    area.widget().width(),
                    editor.tabs.width(),
                    editor.workspaces._minimum_panel_width(),
                )
    editor.library_panel.density.setValue(3)
    assert settings.value("tileSize", type=int) == 3
    assert settings.value("light", type=bool)
    editor.light_action.trigger()
    assert colors(editor) is DARK and editor.current_image is source
    assert not editor.isWindowModified()


def test_theme_change_resizes_current_panel_without_navigation(app, editor):
    editor.resize(900, 600)
    params = editor.color_panel.parameters
    params.widget().setMinimumWidth(396)
    editor.workspaces.theme_button.click()
    app.processEvents()
    assert params.viewport().width() >= 396
    assert params.horizontalScrollBar().maximum() == 0


def test_exact_value_keyboard_and_reveal(app, editor):
    panel = editor.color_panel
    number = panel.exposure_slider.numeric
    panel.parameters.ensureWidgetVisible(number)
    number.setFocus()
    number.selectAll()
    QTest.keyClicks(number, number.locale().toString(0.37, "f", 2))
    QTest.keyClick(number, Qt.Key_Return)
    until(app, lambda: editor.thread is None and editor._current_params is not None)
    assert editor._current_params.exposure == 0.37
    assert panel.exposure_slider.slider.value() == 37
    editor.undo()
    assert number.value() == 0
    panel.more.click()
    until(app, lambda: panel.effects.isVisible() and not panel.reveal.state().value)
    editor.reduce_motion.setChecked(True)
    panel.more.click()
    assert panel.effects.isHidden()
    panel.more.click()
    assert panel.effects.isVisible() and not panel.reveal.state().value


def test_overlay_tint_and_opacity_are_preview_only(app, editor):
    panel = editor.agi_panel
    editor.tabs.setCurrentIndex(Workspace.SUBJECT)
    mask = np.full(editor.current_image.shape[:2], 194, np.uint8)
    original = mask.copy()
    editor._use_selection(mask)
    app.processEvents()
    view = panel.image_view

    def center():
        image = view.grab().toImage()
        return image.pixelColor(image.rect().center())

    first = center()
    panel.tints.buttons()[2].click()
    assert first != center()
    panel.opacity.setValue(0)
    assert center().red() == int(editor.current_image[0, 0, 2])
    np.testing.assert_array_equal(panel.selection, original)
    assert panel.selection is mask and not editor.isWindowModified()
    panel.clear_selection_btn.click()
    assert panel.opacity.value() == 50 and not panel.overlay_controls.isVisible()


def test_3d_motion_stops_when_hidden_or_reduced(app, editor, monkeypatch):
    monkeypatch.delenv("AIP_LOW_MEMORY", raising=False)
    editor.reduce_motion.setChecked(False)
    preview = editor.agi_panel.preview
    editor.tabs.setCurrentIndex(Workspace.STUDIO)
    preview.set_busy(True)
    assert preview.spin.isActive()
    editor.tabs.setCurrentIndex(Workspace.GRADE)
    assert not preview.spin.isActive()
    editor.tabs.setCurrentIndex(Workspace.STUDIO)
    assert preview.spin.isActive()
    editor.reduce_motion.setChecked(True)
    assert not preview.spin.isActive()
    preview.set_busy(False)
    editor.reduce_motion.setChecked(False)
    monkeypatch.setenv("AIP_LOW_MEMORY", "1")
    preview.set_busy(True)
    assert not preview.spin.isActive()


def test_density_preserves_selection_without_decoding_again(editor, app, monkeypatch):
    panel = editor.library_panel
    editor.tabs.setCurrentIndex(Workspace.LIBRARY)
    path = editor.current_file_path
    panel.show_search_results([{"path": path, "id": "1"}])
    tile = panel._thumbnails[0]
    until(app, lambda: tile._source is not None)
    tile.clicked.emit(path)

    def unexpected(*args):
        raise AssertionError("thumbnail decoded again")

    monkeypatch.setattr("src.ui.image_library_panel.load_thumbnail", unexpected)
    for step in [0, 3, 2]:
        panel.density.setValue(step)
        assert tile.img_label.width() == 112 + step * 32
        assert panel.selected == {path: "1"}
    panel.show_search_results([])
    assert panel.empty.isVisible() and panel.scroll.isHidden()


def test_comparison_keyboard_controls(editor):
    canvas = editor.image_viewer.image_label
    editor.compare_btn.trigger()
    QTest.keyClick(canvas, Qt.Key_Left)
    assert canvas._compare_position == 0.49
    QTest.keyClick(canvas, Qt.Key_Right, Qt.ShiftModifier)
    assert canvas._compare_position == 0.59
    QTest.keyClick(canvas, Qt.Key_Home)
    assert canvas._compare_position == 0.5
    editor.compare_btn.trigger()
    assert canvas.focusPolicy() == Qt.NoFocus
