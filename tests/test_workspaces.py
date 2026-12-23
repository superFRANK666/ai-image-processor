"""Regression tests for workspace transitions, exports and shared controls."""

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QMessageBox,
    QPushButton,
    QScrollArea,
)

from src.ai import ColorGradingParams
from src.ui.image_library_panel import ImageLibraryPanel
from src.ui.image_picker_dialog import ImagePickerDialog

from .gui import until


def test_shared_canvas_and_small_window(app, editor):
    editor.resize(900, 600)
    editor.compare_btn.trigger()
    canvas = editor.image_viewer.image_label
    canvas.set_zoom(8)
    for index in (1, 2, 3, 0):
        editor.workspaces.nav.button(index).click()
        app.processEvents()
        assert editor.tabs.currentIndex() == index
        assert canvas is editor.agi_panel.image_view
        assert canvas.selecting == (index == 1)
        assert editor.workspaces.stage.isVisible() == (index != 3)
        assert editor.agi_panel.preview.isVisible() == (index == 2)
        assert not editor.compare_btn.isChecked()
        for area in editor.findChildren(QScrollArea):
            if area.isVisible():
                assert area.horizontalScrollBar().maximum() == 0, (
                    index,
                    type(area.widget()).__name__,
                    area.viewport().width(),
                    area.widget().minimumSizeHint().width(),
                    area.widget().width(),
                )
    assert canvas._zoom == 8
    editor.panel_action.trigger()
    assert editor.tabs.isHidden()
    editor.workspaces.nav.button(3).click()
    assert editor.library_panel.isVisible()
    editor.workspaces.nav.button(0).click()
    assert editor.color_panel.isVisible()


def test_adjustments_keep_assets_but_new_document_invalidates_them(app, editor):
    panel = editor.agi_panel
    mask = np.ones(editor.current_image.shape[:2], np.uint8) * 255
    editor._use_selection(mask)
    mesh = object()
    frames = [editor.current_image, editor.current_image.copy()]
    panel.set_animation(frames, mesh=mesh)
    editor.tabs.setCurrentIndex(2)
    panel.timeline.setValue(1)
    editor.tabs.setCurrentIndex(0)
    editor.apply_color_grading(ColorGradingParams(exposure=0.5))
    until(app, lambda: editor.thread is None)
    for change in (editor.undo, editor.redo, editor.reset_image):
        change()
        assert panel.selection is mask and panel.preserve_mask
        assert panel.get_current_mesh() is mesh
        assert panel.preview.index == 1 and panel._frames is frames
        assert not panel.stale.isHidden()
        assert all(a.isEnabled() for a in editor.export_menu.subject_exports)
    editor._opened(frames[1], "new.png")
    assert panel.get_current_mesh() is None and panel.selection is None
    assert panel.stale.isHidden() and not panel._frames
    assert not any(a.isEnabled() for a in editor.export_menu.subject_exports)


def test_export_copy_keeps_document_dirty(app, editor, monkeypatch, tmp_path):
    editor.apply_color_grading(ColorGradingParams(exposure=0.5))
    until(app, lambda: editor.thread is None)
    path = editor.current_file_path
    dest = tmp_path / "copy.png"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *args: (str(dest), "PNG (*.png)")
    )
    editor.export_menu.export_copy.trigger()
    until(app, lambda: editor.thread is None)
    assert dest.is_file() and editor.isWindowModified()
    assert editor.current_file_path == path and editor._saved_params is None


def test_group_reset_leaves_other_groups_unchanged(app, editor):
    editor.apply_color_grading(ColorGradingParams(exposure=0.004, temperature=21))
    until(app, lambda: editor.thread is None)
    group = next(
        g for g in editor.color_panel.findChildren(QGroupBox) if g.title() == "基础调整"
    )
    next(b for b in group.findChildren(QPushButton) if b.text() == "重置本组").click()
    until(
        app,
        lambda: (
            editor.thread is None and not editor.color_panel._debounce_timer.isActive()
        ),
    )
    assert (
        editor._current_params.exposure == 0
        and editor._current_params.temperature == 21
    )


def test_library_preview_batch_and_remove_only_index(app, editor, db, monkeypatch):
    editor._deferred_init()
    until(app, lambda: editor.image_db is db)
    path = editor.current_file_path
    db.add_image(path, editor.current_image)
    editor.open_library_manager()
    panel = editor.library_panel
    panel.refresh()
    panel._thumbnails[0].clicked.emit(path)
    until(app, lambda: not panel.preview.pixmap().isNull())
    assert path in panel.description.toPlainText() and panel.batch_btn.isEnabled()
    assert editor.thread is None
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    panel.remove_btn.click()
    assert Path(path).exists() and db.get_image_count() == 0
    assert not panel.selected and not panel._thumbnails


def test_picker_pages_keep_order_and_single_selection(app, db, tmp_path, monkeypatch):
    monkeypatch.setattr("src.ui.image_library_panel.load_thumbnail", lambda *args: None)
    rows = []
    for i in range(51):
        path = tmp_path / f"file{i}.png"
        path.touch()
        rows.append({"path": str(path), "id": str(i)})
    monkeypatch.setattr(
        db,
        "get_images_by_group",
        lambda group, limit, offset: rows[offset : offset + limit],
    )
    for multiple in (True, False):
        dialog = ImagePickerDialog(db, multiple)
        browser = dialog.browser
        assert isinstance(browser, ImageLibraryPanel)
        assert browser.import_btn.isHidden() and browser.rebuild_btn.isHidden()
        browser._on_thumbnail_clicked(rows[1]["path"])
        browser.following.click()
        assert len(browser._thumbnails) == 1
        browser._on_thumbnail_clicked(rows[-1]["path"])
        expected = [rows[-1]["path"]]
        if multiple:
            expected.insert(0, rows[1]["path"])
        assert dialog.get_selected_paths() == expected
        browser.previous.click()
        assert len(browser._thumbnails) == 50
        dialog.reject()
        dialog.deleteLater()


def test_model_menu_routes_and_releases_cached_document(app, editor):
    from unittest.mock import Mock

    editor.settings_menu.actions()[0].menu().actions()[1].trigger()
    assert editor._text_mode == "rules"
    editor.settings_menu.actions()[1].menu().actions()[2].trigger()
    assert editor.agi_panel.segment_backend.currentData() == "grabcut"
    camera = Mock()
    editor.model_manager.register_model("agi_camera", lambda: camera)
    editor.model_manager.load_model_sync("agi_camera")
    camera.current_image = editor.current_image
    editor._opened(np.zeros_like(editor.current_image), "second.png")
    camera.release_image.assert_called_once()


def test_sidebar_reserves_space_for_native_control_metrics(editor, app):
    editor.resize(900, 600)
    params = editor.color_panel.parameters
    params.widget().setMinimumWidth(396)
    for index in (1, 3, 0):
        editor.workspaces.nav.button(index).click()
        app.processEvents()
    assert params.viewport().width() >= 396
    assert params.horizontalScrollBar().maximum() == 0
