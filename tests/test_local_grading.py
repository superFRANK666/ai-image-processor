from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog

from src.ai import ColorGradingEngine, ColorGradingParams
from src.ai import local_grading as module
from src.ai.cutout import CutoutOptions, bounds, composite, refine_mask, save_cutout
from src.ai.local_grading import LocalGrade
from src.utils.pixels import read_pixels

from .gui import until


@pytest.fixture
def scene():
    h, w = 253, 337
    image = np.random.default_rng(53).integers(256, size=(h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (150, 131), 99, 255, -1)
    return image, mask


@pytest.fixture
def grade():
    return LocalGrade(
        ColorGradingParams(
            contrast=1.2,
            grain=15,
            vignette=21,
            clarity=25,
            tone_curve=[(0, 0), (128, 172), (255, 255)],
        ),
        ColorGradingParams(dehaze=25, temperature=-12, saturation=0.5),
        35,
        79,
    )


def test_local_two_streams_match_independent_renders(scene, grade, monkeypatch):
    image, mask = scene
    original = image.copy()
    options = CutoutOptions(mode="local", local=grade, feather=11)
    soft = refine_mask(mask, options)
    engine = ColorGradingEngine()
    inside = engine.apply_grading(original, grade.subject)
    outside = engine.apply_grading(original, grade.background)
    fg = cv2.addWeighted(inside, 0.35, original, 0.65, 0)
    bg = cv2.addWeighted(outside, 0.79, original, 0.21, 0)
    weight = soft[..., None].astype(np.float64) / 255
    expected = np.rint(fg * weight + bg * (1 - weight)).astype(np.uint8)
    # Force many strips, including seams passing through the feathered edge.
    engine.tile_pixels = image.shape[1] * 17
    monkeypatch.setattr(module, "ColorGradingEngine", lambda: engine)
    actual = composite(image, soft, options)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_allclose(actual, expected, atol=1)
    cropped = replace(options, crop=True, padding=2)
    x, y, right, bottom = bounds(soft, cropped)
    result = composite(image, soft, cropped)
    np.testing.assert_array_equal(result, actual[y:bottom, x:right])


def test_neutral_regions_and_shared_recipes(scene, grade, monkeypatch):
    image, mask = scene
    engine = ColorGradingEngine()
    expected = engine.apply_grading(image, grade.subject)
    streams = Mock(wraps=engine.grading_strips)
    monkeypatch.setattr(engine, "grading_strips", streams)
    monkeypatch.setattr(module, "ColorGradingEngine", lambda: engine)
    same = LocalGrade(grade.subject, grade.subject)
    options = CutoutOptions(mode="local", local=same, feather=0)
    np.testing.assert_array_equal(composite(image, mask, options), expected)
    assert streams.call_count == 1
    neutral = replace(options, local=LocalGrade(grade.subject, grade.background, 0, 0))
    np.testing.assert_array_equal(composite(image, mask, neutral), image)
    subject = replace(options, local=LocalGrade(grade.subject))
    actual = composite(image, mask, subject)
    np.testing.assert_array_equal(actual[mask == 0], image[mask == 0])
    np.testing.assert_array_equal(actual[mask > 0], expected[mask > 0])


def test_photo_opacity_independent_of_region_mask(scene, grade, tmp_path):
    image, mask = scene
    options = CutoutOptions(mode="local", local=grade, invert=True, feather=3)
    opacity = np.tile(np.arange(mask.shape[1], dtype=np.uint8), (len(mask), 1))
    path = tmp_path / "局部.png"
    output, w, h = save_cutout(path, image, mask, options, source_alpha=opacity)
    assert output == path and (h, w) == mask.shape
    rgb, alpha = read_pixels(output)
    expected = composite(image, refine_mask(mask, options), options)
    np.testing.assert_array_equal(alpha, opacity)
    np.testing.assert_array_equal(rgb[opacity > 0], expected[opacity > 0])
    assert not rgb[opacity == 0].any()
    with pytest.raises(ValueError, match="透明通道"):
        composite(image, mask, options, source_alpha=opacity[1:])


def test_cancel_local_render_never_publishes(scene, grade, tmp_path, monkeypatch):
    engine = ColorGradingEngine()
    engine.tile_pixels = 4096
    monkeypatch.setattr(module, "ColorGradingEngine", lambda: engine)
    options = CutoutOptions(mode="local", local=grade)
    checks = iter(range(20))
    with pytest.raises(InterruptedError):
        save_cutout(
            tmp_path / "cancelled.png",
            *scene,
            options,
            cancelled=lambda: next(checks) >= 10,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bad", [-1, True, 101, 23.5])
def test_reject_invalid_strength(bad):
    with pytest.raises(ValueError, match="强度"):
        LocalGrade(subject_amount=bad)


def test_local_ui_swap_compare_and_export(app, editor, tmp_path, monkeypatch):
    source = np.full((80, 120, 3), (25, 48, 210), np.uint8)
    mask = np.zeros(source.shape[:2], np.uint8)
    mask[:, 60:] = 255
    editor._opened(source, str(tmp_path / "原片.png"))
    editor._use_selection(mask)
    panel = editor.agi_panel
    assert panel.cutout_btn.isEnabled()
    recipe = ColorGradingParams(exposure=-0.5)
    editor.color_panel.recipes.store.save("半档", recipe)
    path = tmp_path / "调色.png"

    def inspect(dialog):
        dialog.resize(770, 520)
        dialog.show()

        def ready():
            until(app, lambda: dialog.worker is None and not dialog._timer.isActive())
            assert dialog.save_btn.isEnabled()

        ready()
        assert dialog.mode.currentData() == "local"
        area = dialog.local
        assert area.isVisible() and not dialog.clean.isVisible()
        assert (
            not area.subject_amount.isEnabled() and area.background_amount.isEnabled()
        )
        frame = dialog.canvas._frame
        subject = frame.pixelColor(100, 20)
        background = frame.pixelColor(10, 20)
        assert subject.red() == 210 and subject.blue() == 25
        assert background.red() == background.blue() == background.green()
        QTest.mousePress(dialog.before_btn, Qt.LeftButton)
        assert dialog.canvas._before.pixelColor(10, 20) == subject
        dialog.grab()
        QTest.mouseRelease(dialog.before_btn, Qt.LeftButton)
        assert dialog.canvas._before is None
        area.subject.setCurrentIndex(area.subject.findText("我的 · 半档"))
        area.subject_amount.setValue(43)
        area.swap.click()
        ready()
        assert area.background.currentData() == recipe
        assert area.background_amount.value() == 43
        assert area.subject.currentText() == "黑白"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *a, **kw: (str(path), "")
        )
        dialog.save_btn.click()
        ready()
        expected = composite(source, mask, dialog._options())
        np.testing.assert_array_equal(read_pixels(path)[0], expected)
        dialog.reject()
        dialog.deleteLater()
        return 0

    monkeypatch.setattr(editor, "_run_tool", inspect)
    panel.effect.setCurrentIndex(panel.effect.findData("local"))
    panel.cutout_btn.click()
    assert editor.current_image is source and not editor.isWindowModified()
    assert panel.selection is mask
    panel.clear_selection_btn.click()
    assert not panel.cutout_btn.isEnabled()
