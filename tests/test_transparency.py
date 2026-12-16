"""Round trips between the editor, the mask tool, 3D and the file system."""

from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.ai import ColorGradingParams
from src.utils.image_io import imwrite
from src.utils.pixels import output_pixels, read_pixels, read_selection

from .gui import until


def gradient():
    # All 256 alpha values, including a shadow below the binary threshold.
    alpha = np.tile(np.arange(256, dtype=np.uint8), (64, 1))
    image = np.full((*alpha.shape, 3), (32, 80, 167), np.uint8)
    return image, alpha


@pytest.mark.parametrize("extension", ["png", "webp", "tiff"])
def test_alpha_file_round_trip(tmp_path, extension):
    image, alpha = gradient()
    path = tmp_path / f"半透明.{extension}"
    assert imwrite(path, output_pixels(image, alpha, path.suffix))
    _, actual = read_pixels(path)
    np.testing.assert_array_equal(actual, alpha)
    np.testing.assert_array_equal(read_selection(path, alpha.shape), alpha)


def test_flatten_keeps_undo_buffers_intact():
    image, alpha = gradient()
    original = image.copy()
    actual = output_pixels(image, alpha, ".JPEG")
    a = alpha[..., None].astype(np.float64) / 255
    expected = np.rint(original * a + 255 * (1 - a)).astype(np.uint8)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("compression", ["raw", "tiff_lzw"])
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_tiff_orientation_applied_once(tmp_path, compression, mode):
    path = tmp_path / "竖版.tiff"
    image, alpha = gradient()
    rgba = Image.fromarray(np.dstack((image, alpha)))
    source = rgba.convert(mode)
    source.save(path, tiffinfo={274: 6}, compression=compression)
    decoded, matte = read_pixels(path)
    expected = np.rot90(np.asarray(source.convert("RGB")), k=-1)
    np.testing.assert_array_equal(decoded[..., ::-1], expected)
    if mode == "RGBA":
        np.testing.assert_array_equal(matte, np.rot90(alpha, k=-1))
    assert read_pixels(path, 128)[0].shape == (128, 32, 3)


def test_import_opaque_gray_exif_and_faint_mask(tmp_path):
    _, alpha = gradient()
    path = tmp_path / "蒙版.png"
    gray = Image.fromarray(alpha).convert("RGBA")
    exif = gray.getexif()
    exif[274] = 6
    gray.save(path, exif=exif)
    rotated = np.rot90(alpha, k=-1)
    np.testing.assert_array_equal(read_selection(path, rotated.shape), rotated)
    alpha[:] = 0
    alpha[4, 5] = 1
    Image.fromarray(alpha).save(path)
    np.testing.assert_array_equal(read_selection(path, alpha.shape), alpha)
    with pytest.raises(ValueError, match="同尺寸"):
        read_selection(path, (10, 10))
    Image.fromarray(alpha * 0).save(path)
    with pytest.raises(ValueError, match="全黑"):
        read_selection(path, alpha.shape)


def test_editor_alpha_history_compare_save_and_reset(app, editor, tmp_path):
    image, alpha = gradient()
    path = tmp_path / "渐变.png"
    assert imwrite(path, np.dstack((image, alpha)))
    editor.load_image(str(path))
    until(app, lambda: editor.thread is None)
    original = editor.current_image
    assert "透明通道" in editor.image_info_label.text()
    assert editor.color_panel.tone.graph.counts[0].sum() == np.count_nonzero(alpha)
    editor.apply_color_grading(ColorGradingParams(exposure=0.75))
    until(app, lambda: editor.thread is None)
    processed = editor.current_image
    assert processed.mean() > original.mean()
    editor.undo()
    assert editor.current_image is original
    editor.redo()
    assert editor.current_image is processed
    label = editor.image_viewer.image_label
    current_frame = label._image
    editor.compare_btn.trigger()
    assert label._image is current_frame
    for buffer in (label._original, label._image):
        assert buffer.pixelColor(123, 2).alpha() == 123
    editor.grab()
    target = tmp_path / "调色.png"
    editor._save(str(target))
    until(app, lambda: editor.thread is None)
    assert not editor.isWindowModified()
    saved, saved_alpha = read_pixels(target)
    np.testing.assert_array_equal(saved, processed)
    np.testing.assert_array_equal(saved_alpha, alpha)
    np.testing.assert_array_equal(read_pixels(path)[0], image)
    white = tmp_path / "白底.jpg"
    editor._save(str(white))
    until(app, lambda: editor.thread is None)
    assert "合成白底" in editor.statusbar.currentMessage()
    assert read_pixels(white)[0][10, 0].min() >= 250
    np.testing.assert_array_equal(editor.current_alpha, alpha)
    np.testing.assert_array_equal(editor.current_image, saved)
    editor.load_image(str(white))
    until(app, lambda: editor.thread is None)
    assert editor.current_alpha is None
    assert not editor.agi_panel.alpha_btn.isEnabled()
    assert not label._image.hasAlphaChannel()
    assert label._original is None


def test_compare_composites_each_half_only_once(app):
    from src.ui.image_viewer import ImageLabel

    label = ImageLabel()
    label.resize(192, 96)
    image = np.full((96, 192, 3), 210, np.uint8)
    alpha = np.full(image.shape[:2], 128, np.uint8)
    label.set_image(image, alpha)
    single = label.grab().toImage()
    label.set_compare_mode(image, image, alpha)
    compare = label.grab().toImage()
    for x in (32, 160):
        x = round(x * compare.devicePixelRatio())
        assert single.pixelColor(x, 20) == compare.pixelColor(x, 20)
        assert 110 < compare.pixelColor(x, 20).red() < 160
    label.deleteLater()


def test_all_transparent_has_no_clipping_or_auto_curve(app, editor, monkeypatch):
    image, alpha = gradient()
    editor._opened(image, "clear.png", alpha * 0)
    tone = editor.color_panel.tone
    assert not tone.graph.counts.any() and not tone.auto_button.isEnabled()
    assert "无可见" in tone.clipping.text()
    warn = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warn)
    editor.agi_panel.alpha_btn.click()
    until(app, lambda: editor.thread is None)
    warn.assert_called_once()
    assert editor.agi_panel.selection is None


def test_mask_import_and_apply_without_model(app, editor, tmp_path, monkeypatch):
    image, alpha = gradient()
    path = tmp_path / "透明.png"
    editor._opened(image, str(path), alpha)
    editor.tabs.setCurrentIndex(1)
    app.processEvents()
    panel = editor.agi_panel
    panel.alpha_btn.click()
    until(app, lambda: editor.thread is None)
    assert panel.selection is alpha
    panel.source.setCurrentIndex(1)
    assert panel.cutout_btn.isEnabled() and panel.generate_btn.isEnabled()
    assert editor.model_manager.get_model("agi_camera") is None
    panel.clear_selection_btn.click()
    assert panel.selection is None
    mask_path = tmp_path / "灰度.png"
    matte = 255 - alpha
    Image.fromarray(matte).save(mask_path)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *a, **kw: (str(mask_path), "")
    )
    panel.import_mask_btn.click()
    until(app, lambda: editor.thread is None)
    np.testing.assert_array_equal(panel.selection, matte)
    # Bad imports must not discard a previously accepted mask.
    warn = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warn)
    Image.fromarray(matte[1:]).save(mask_path)
    panel.import_mask_btn.click()
    until(app, lambda: editor.thread is None)
    warn.assert_called_once()
    np.testing.assert_array_equal(panel.selection, matte)
    output = tmp_path / "副本.png"

    def apply(dialog):
        dialog.show()
        until(app, lambda: dialog.worker is None and not dialog._timer.isActive())
        assert dialog.feather.value() == 0
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *a, **kw: (str(output), "")
        )
        dialog.save_btn.click()
        until(app, lambda: dialog.worker is None)
        dialog.apply_btn.click()
        until(app, lambda: not dialog.isVisible())
        dialog.deleteLater()
        return dialog.result()

    monkeypatch.setattr(editor, "_run_tool", apply)
    editor.open_cutout()
    np.testing.assert_array_equal(panel.selection, matte)
    np.testing.assert_array_equal(read_pixels(output)[1], matte)
    np.testing.assert_array_equal(editor.current_alpha, alpha)
    assert editor.model_manager.get_model("agi_camera") is None
    assert not editor.isWindowModified()


def test_imported_mask_to_3d_then_segment_on_demand(app, editor, monkeypatch):
    from src.ai.agi_camera import AGICamera, Animation3DRenderer, ObjectSegmenter

    image, alpha = gradient()
    editor._opened(image, "透明.png", alpha)
    editor.agi_panel.alpha_btn.click()
    until(app, lambda: editor.thread is None)
    capture = Mock(return_value=object())
    render = Mock(return_value=[np.zeros((10, 10, 3), np.uint8)])
    monkeypatch.setattr(AGICamera, "capture_to_3d", capture)
    monkeypatch.setattr(Animation3DRenderer, "render_rotation_frames", render)
    monkeypatch.setattr(ObjectSegmenter, "_load_model", lambda self: None)
    editor.agi_panel.source.setCurrentIndex(1)
    editor.agi_panel.generate_btn.click()
    until(app, lambda: editor.thread is None)
    camera = editor.model_manager.get_model("agi_camera")
    assert camera.current_mask is alpha
    np.testing.assert_array_equal(camera.get_selected_object_image()[..., 3], alpha)
    assert "segmenter" not in vars(camera)
    # A translucent subject must be blended against the 3D preview's dark
    # background. Treating any nonzero value as opaque would reveal the edge.
    a = alpha[..., None].astype(np.float64) / 255
    expected = np.rint(image * a + 30 * (1 - a)).astype(np.uint8)
    np.testing.assert_array_equal(capture.call_args.args[0], expected)
    assert editor.agi_panel._frames is render.return_value
    editor._on_object_path_selected([(2, 2), (40, 2), (40, 40), (2, 40)])
    until(app, lambda: editor.thread is None)
    assert camera.segmenter.current_image is image
    assert camera.current_mask[15, 15] == 255 and camera.current_mask[55, 55] == 0
    assert not editor.agi_panel.preserve_mask
    np.testing.assert_array_equal(editor.current_alpha, alpha)
