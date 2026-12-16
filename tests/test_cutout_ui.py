import threading
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog

from src.ai import ColorGradingParams
from src.ui import cutout_dialog
from src.ui.cutout_dialog import CutoutDialog

from .gui import until


def ready(app, dialog):
    until(app, lambda: not dialog._timer.isActive() and dialog.worker is None)


@pytest.fixture
def dialog(app, tmp_path):
    image = np.full((240, 400, 3), (22, 44, 99), np.uint8)
    mask = np.zeros((240, 400), dtype=np.uint8)
    mask[60:180, 120:280] = 255
    panel = CutoutDialog(image, mask, tmp_path / "照片.png")
    panel.show()
    panel.feather.setValue(0)
    ready(app, panel)
    yield panel
    panel.reject()
    until(app, lambda: panel.worker is None and not panel.isVisible())
    panel.deleteLater()
    app.sendPostedEvents(None, QEvent.DeferredDelete)


def test_brush_history_and_png_uses_source_coordinates(
    app, dialog, tmp_path, monkeypatch
):
    dialog.resize(770, 520)
    dialog.canvas._zoom = 2
    app.processEvents()
    center = dialog.canvas.rect().center()
    x, y = dialog.canvas._position(center)
    QTest.mouseClick(dialog.canvas, Qt.RightButton, pos=center)
    ready(app, dialog)
    assert len(dialog.strokes) == 1 and not dialog.strokes[0].add
    dialog.undo_btn.click()
    assert not dialog.strokes and dialog.redo_btn.isEnabled()
    dialog.redo_btn.click()
    assert len(dialog.strokes) == 1
    dialog.grab()
    ready(app, dialog)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **kw: (str(tmp_path / "抠图"), "")
    )
    dialog.save_btn.click()
    ready(app, dialog)
    with Image.open(tmp_path / "抠图.png") as output:
        assert output.size == (400, 240)
        assert output.getpixel((x, y)) == (0, 0, 0, 0)
        assert output.getpixel((160, 120)) == (99, 44, 22, 255)
    assert dialog.mask[y, x] == 255
    dialog.apply_btn.click()
    until(app, lambda: not dialog.isVisible())
    assert dialog.selection[y, x] == 0


def test_new_stroke_clears_redo_and_updates_crop(app, dialog):
    canvas = dialog.canvas
    center = canvas.rect().center()
    QTest.mouseClick(canvas, Qt.RightButton, pos=center)
    dialog.undo_btn.click()
    QTest.mousePress(canvas, Qt.LeftButton, pos=center)
    QTest.mouseMove(canvas, center + QPoint(240, 0))
    canvas.grab()
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=center + QPoint(240, 0))
    assert len(dialog.strokes[0].points) >= 2 and not dialog.redo
    dialog.crop.click()
    dialog.overlay.click()
    ready(app, dialog)
    assert canvas._crop is not None
    assert canvas._crop[2] > 0.5
    dialog.grab()


def test_background_chooser_and_cached_preview(app, dialog, tmp_path, monkeypatch):
    dialog.mode.setCurrentIndex(dialog.mode.findData("photo"))
    ready(app, dialog)
    assert not dialog.save_btn.isEnabled()
    path = tmp_path / "背景.png"
    Image.new("RGB", (357, 480), "lime").save(path)
    monkeypatch.setattr(cutout_dialog, "pick_images", lambda *a, **kw: [str(path)])
    decoder = Mock(wraps=cutout_dialog.load_backdrop)
    monkeypatch.setattr(cutout_dialog, "load_backdrop", decoder)
    dialog.photo_btn.click()
    ready(app, dialog)
    assert dialog.save_btn.isEnabled()
    assert dialog.canvas._frame.pixelColor(0, 0).green() == 255
    for i in range(20):
        dialog.feather.setValue(i)
    ready(app, dialog)
    assert decoder.call_count == 1
    dialog.anchor.setCurrentIndex(1)
    ready(app, dialog)
    assert decoder.call_count == 2
    dialog.mode.setCurrentIndex(dialog.mode.findData("mask"))
    ready(app, dialog)
    assert dialog.canvas._frame.isGrayscale()


@pytest.mark.parametrize("close", [False, True])
def test_close_or_cancel_during_full_render(app, dialog, monkeypatch, tmp_path, close):
    entered, release = threading.Event(), threading.Event()
    save = cutout_dialog.save_cutout

    def slow(*args, **kwargs):
        entered.set()
        release.wait(4)
        return save(*args, **kwargs)

    monkeypatch.setattr(cutout_dialog, "save_cutout", slow)
    target = tmp_path / "large.png"
    dialog._start("export", target)
    until(app, entered.is_set)
    if close:
        assert not dialog.close()
    else:
        dialog.stop_btn.click()
    assert dialog.isVisible()
    release.set()
    until(app, lambda: dialog.worker is None)
    assert dialog.isVisible() != close
    assert not target.exists()


def test_selection_refinement_is_reused_by_camera_then_cleared(
    app, editor, monkeypatch
):
    from src.ai.agi_camera import ObjectSegmenter

    monkeypatch.setattr(ObjectSegmenter, "_load_model", lambda self: None)
    editor.tabs.setCurrentIndex(1)
    app.processEvents()
    panel = editor.agi_panel
    panel.box_mode_btn.click()
    panel.box_mode_btn.click()
    assert panel.box_mode_btn.isChecked() and not panel.point_mode_btn.isChecked()
    panel.path_mode_btn.click()
    view = panel.image_view
    QTest.mouseClick(view, Qt.LeftButton, pos=QPoint(1, 1))
    assert editor.thread is None

    def pos(x, y):
        target = view._target()
        return QPoint(target.x() + round(x * target.width() / view._image.width()),
                      target.y() + round(y * target.height() / view._image.height()))

    QTest.mousePress(view, Qt.LeftButton, pos=pos(10, 5))
    for xy in ((71, 5), (71, 40), (10, 40)):
        QTest.mouseMove(view, pos=pos(*xy))
    QTest.mouseRelease(view, Qt.LeftButton, pos=pos(10, 5))
    until(app, lambda: editor.thread is None)
    camera = editor.model_manager.get_model("agi_camera")
    assert panel.cutout_btn.isEnabled()
    assert camera.current_mask[24, 40] == 255
    assert view is editor.image_viewer.image_label and view._mask is camera.current_mask
    encode = Mock(wraps=camera.segmenter.set_image)
    monkeypatch.setattr(camera.segmenter, "set_image", encode)
    editor._on_object_path_selected([(10, 5), (70, 5), (70, 41), (10, 41)])
    until(app, lambda: editor.thread is None)
    encode.assert_not_called()

    def refine(tool):
        tool.show()
        tool.feather.setValue(0)
        # The geometric centre of an even-sized image lies between four pixels.
        tool.radius.setValue(4)
        ready(app, tool)
        QTest.mouseClick(tool.canvas, Qt.RightButton, pos=tool.canvas.rect().center())
        ready(app, tool)
        tool.apply_btn.click()
        until(app, lambda: not tool.isVisible())
        tool.deleteLater()
        return tool.result()

    monkeypatch.setattr(editor, "_run_tool", refine)
    panel.cutout_btn.click()
    assert camera.current_mask[24, 40] == 0
    assert (
        view._mask is camera.current_mask and panel.cutout_btn.isEnabled()
    )
    assert camera.get_selected_object_image().shape[2] == 4
    assert not editor.isWindowModified()
    panel.clear_selection_btn.click()
    assert not panel.cutout_btn.isEnabled() and camera.current_mask is None
    editor._on_object_path_selected([(0, 0), (30, 0), (30, 30)])
    until(app, lambda: editor.thread is None)
    assert camera.has_selection()
    selection = panel.selection
    editor.apply_color_grading(ColorGradingParams(exposure=1))
    until(app, lambda: editor.thread is None)
    assert panel.cutout_btn.isEnabled() and panel.selection is selection
    assert not camera.has_selection() and camera.segmenter.current_image is None
    editor.undo()
    assert view._mask is selection and not camera.has_selection()
    editor._opened(np.zeros((6, 4, 3), np.uint8), "new.png")
    assert camera.current_image is None and not panel._has_selection
