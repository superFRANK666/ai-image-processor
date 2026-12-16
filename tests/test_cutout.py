from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

from src.ai.cutout import (
    CutoutOptions,
    Stroke,
    bounds,
    composite,
    load_backdrop,
    refine_mask,
    save_cutout,
)


@pytest.fixture
def subject():
    mask = np.zeros((40, 60), np.uint8)
    mask[8:32, 20:45] = 255
    image = np.full((40, 60, 3), (180, 0, 0), np.uint8)
    image[mask > 0] = [0, 0, 220]
    return image, mask


def test_transparent_png_has_no_hidden_background_and_original_is_untouched(
    subject, tmp_path
):
    image, mask = subject
    original = image.copy()
    target = tmp_path / "透明.png"
    target.write_bytes(b"do not replace")
    name, w, h = save_cutout(target, image, mask, CutoutOptions(feather=0))
    assert (w, h) == (60, 40) and name.name == "透明_2.png"
    assert target.read_bytes() == b"do not replace"
    with Image.open(name) as loaded:
        assert loaded.mode == "RGBA"
        pixels = np.asarray(loaded)
        np.testing.assert_array_equal(pixels[..., 3], mask)
        assert not pixels[mask == 0].any()
        assert (pixels[mask > 0, :3] == [220, 0, 0]).all()
    np.testing.assert_array_equal(image, original)


def test_feather_cleanup_reduces_spill_but_retains_the_same_alpha(subject):
    image, mask = subject
    options = CutoutOptions(feather=3)
    alpha = refine_mask(mask, options)
    assert 0 < alpha[17, 19] < 128
    raw = composite(image, alpha, replace(options, clean_edges=False))
    clean = composite(image, alpha, options)
    assert raw[17, 19, 0] == 180
    assert clean[17, 19, 0] == 0
    assert clean[17, 19, 2] == 220
    np.testing.assert_array_equal(raw[..., 3], clean[..., 3])
    np.testing.assert_array_equal(clean[alpha == 255, :3], image[alpha == 255])


def test_crop_keeps_feather_and_clamps_padding(subject):
    image, mask = subject
    options = CutoutOptions(mode="mask", crop=True, padding=2, feather=2)
    alpha = refine_mask(mask, options)
    assert bounds(alpha, options) == (16, 4, 49, 36)
    actual = composite(image, alpha, options)
    np.testing.assert_array_equal(actual, alpha[4:36, 16:49])
    assert bounds(mask, replace(options, padding=500)) == (0, 0, 60, 40)
    single = np.zeros_like(mask)
    single[-1, -1] = 255
    assert bounds(single, replace(options, padding=0)) == (59, 39, 60, 40)


def test_brush_radius_order_invert_and_offset(subject):
    _, mask = subject
    original = mask.copy()
    opts = CutoutOptions(feather=0)
    line = Stroke(((4, 4), (55, 35)), 2, True)
    erase = Stroke(((4, 4),), 3, False)
    alpha = refine_mask(mask, opts, [line, erase])
    assert alpha[4, 4] == 0 and alpha[35, 55] == 255
    inverted = refine_mask(mask, replace(opts, invert=True), [erase])
    assert inverted[20, 30] == 0 and inverted[1, 1] == 255 and inverted[4, 4] == 0
    assert cv2.countNonZero(
        refine_mask(mask, replace(opts, offset=2))
    ) > cv2.countNonZero(mask)
    assert cv2.countNonZero(
        refine_mask(mask, replace(opts, offset=-2))
    ) < cv2.countNonZero(mask)
    np.testing.assert_array_equal(mask, original)


def test_solid_background_rgb_and_half_opacity(subject):
    image, mask = subject
    mask[20, 21] = 128
    options = CutoutOptions(mode="solid", color=(0, 200, 121), feather=0)
    result = composite(image, mask, options)
    assert result.shape == image.shape
    assert result[0, 0].tolist() == [121, 200, 0]
    assert result[20, 21].tolist() == [60, 100, 110]
    assert result[20, 31].tolist() == image[20, 31].tolist()


def test_blur_excludes_subject_color_and_avoids_dark_fringe(subject):
    image, mask = subject
    options = CutoutOptions(mode="blur", blur=4, feather=0)
    result = composite(image, mask, options)
    np.testing.assert_array_equal(result, image)
    image[2, 3] = 255
    blurred = composite(image, mask, options)
    assert blurred[2, 3, 2] < 255
    image.fill(200)
    soft = refine_mask(mask, replace(options, feather=9))
    np.testing.assert_array_equal(
        composite(image, soft, replace(options, blur=1)), image
    )


@pytest.mark.parametrize("mode", ["transparent", "solid", "blur"])
def test_tiling_keeps_edges_continuous(monkeypatch, mode):
    image = np.random.default_rng(51).integers(0, 256, (603, 1061, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (530, 274), 260, 255, -1)
    options = CutoutOptions(mode=mode, blur=13, feather=6)
    alpha = refine_mask(mask, options)
    monkeypatch.setenv("AIP_LOW_MEMORY", "0")
    large_tiles = composite(image, alpha, options)
    monkeypatch.setenv("AIP_LOW_MEMORY", "1")
    small_tiles = composite(image, alpha, options)
    np.testing.assert_allclose(large_tiles, small_tiles, atol=1)


def test_photo_covers_without_stretching_anchor_and_crop(subject, tmp_path):
    image, mask = subject
    path = tmp_path / "背景.png"
    photo = Image.new("RGB", (120, 40), "red")
    photo.paste("blue", (60, 0, 120, 40))
    photo.save(path)
    opts = CutoutOptions(mode="photo", photo=str(path), anchor=(0, 0.5), feather=0)
    left = composite(image, mask, opts)
    right = composite(image, mask, replace(opts, anchor=(1, 0.5)))
    assert left[0, 0].tolist() == [0, 0, 255]
    assert right[0, 0].tolist() == [255, 0, 0]
    np.testing.assert_array_equal(right[mask > 0], image[mask > 0])
    center = replace(opts, anchor=(0.5, 0.5))
    full = composite(image, mask, center)
    cropped = composite(image, mask, replace(center, crop=True, padding=3))
    np.testing.assert_array_equal(cropped, full[5:35, 17:48])
    cached = load_backdrop(center, mask.shape)
    snapshot = cached.copy()
    np.testing.assert_array_equal(composite(image, mask, center, backdrop=cached), full)
    np.testing.assert_array_equal(cached, snapshot)


def test_exif_and_transparency_in_replacement_background(tmp_path):
    photo = tmp_path / "portrait.png"
    Image.new("RGBA", (20, 30), (200, 100, 55, 0)).save(photo)
    opts = CutoutOptions(mode="photo", photo=str(photo))
    assert np.all(load_backdrop(opts, (37, 19)) == 255)
    path = tmp_path / "portrait.jpg"
    exif = Image.Exif()
    exif[274] = 6
    img = Image.new("RGB", (60, 20), "red")
    img.paste("blue", (0, 0, 30, 20))
    img.save(path, exif=exif)
    result = load_backdrop(replace(opts, photo=str(path)), (60, 20))
    assert result[0, 0, 0] > 245
    assert result[-1, 0, 2] > 245


def test_cancelled_or_invalid_selection_creates_nothing(subject, tmp_path):
    image, mask = subject
    opts = CutoutOptions()
    with pytest.raises(InterruptedError):
        save_cutout(
            tmp_path / "test",
            image,
            mask,
            opts,
            cancelled=Mock(side_effect=[False, True]),
        )
    with pytest.raises(ValueError):
        save_cutout(tmp_path / "test", image, np.zeros_like(mask), opts)
    with pytest.raises(ValueError):
        composite(image, mask[:20], opts)
    with pytest.raises(ValueError):
        composite(image, mask, replace(opts, mode="photo"))
    assert not list(tmp_path.iterdir())


def test_cpu_fallback_is_bounded_and_full_resolution(monkeypatch):
    from src.ai.agi_camera import ObjectSegmenter

    monkeypatch.setenv("AIP_LOW_MEMORY", "1")
    monkeypatch.setattr(ObjectSegmenter, "_load_model", lambda self: None)
    segmenter = ObjectSegmenter(use_gpu=False)
    image = np.zeros((1200, 1600, 3), np.uint8)
    segmenter.set_image(image)

    def label(frame, mask, rect, *args):
        assert frame.shape == (480, 640, 3)
        x, y, w, h = rect
        mask[y : y + h, x : x + w] = cv2.GC_PR_FGD

    monkeypatch.setattr(cv2, "grabCut", label)
    result = segmenter.segment_with_box(1200, 900, 400, 300)
    assert result.shape == image.shape[:2]
    assert cv2.boundingRect(result) == (400, 300, 800, 600)
    assert result.dtype == np.uint8 and result.max() == 255
    assert segmenter.segment_with_box(5, 5, 5, 5) is None
    assert segmenter.segment_at_point(800, 600)[600, 800] == 255
