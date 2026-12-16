import errno
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

from src.ai import ColorGradingEngine, ColorGradingParams
from src.batch import main
from src.core import batch
from src.core.batch import ExportOptions, export_images, gather_sources, preview
from src.core.recipes import encode_recipe
from src.utils import publication
from src.utils.image_io import imread, imwrite


def photo(path, size=(60, 40), color=(215, 121, 54)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def test_folder_order_collisions_and_dry_run(tmp_path):
    folder = tmp_path / "原片"
    a = photo(folder / "A.PNG")
    b = photo(folder / "b.jpg")
    c = photo(folder / "更多" / "a.png")
    (folder / "abc.txt").write_text("hello")
    inputs = gather_sources([folder, b, c])
    assert inputs == [a, b, c]
    output = tmp_path / "导出"
    options = ExportOptions(output, format="png")
    plan = list(export_images(inputs, options, dry_run=True))
    assert not output.exists()
    saved = list(export_images(inputs, options))
    assert [r.target for r in plan] == [r.target for r in saved]
    assert [r.target.name for r in saved] == [
        "A_edited.png",
        "b_edited.png",
        "a_edited_2.png",
    ]
    assert all(
        r.size == (60, 40) and r.target.stat().st_size == r.bytes_written for r in saved
    )


def test_source_and_existing_files_are_never_overwritten(tmp_path):
    path = photo(tmp_path / "照片.png")
    old_content = path.read_bytes()
    existing = tmp_path / "照片_2.png"
    existing.write_bytes(b"already here")
    options = ExportOptions(
        tmp_path, format="png", suffix="", params=ColorGradingParams(exposure=1)
    )
    (result,) = export_images([path, path], options)
    assert result.target.name == "照片_3.png"
    assert path.read_bytes() == old_content
    assert existing.read_bytes() == b"already here"
    skip = ExportOptions(tmp_path, format="png", suffix="", skip_existing=True)
    (result,) = export_images([path], skip)
    assert result.status == "skipped" and len(list(tmp_path.iterdir())) == 3


def test_concurrent_exports_reserve_names_exclusively(tmp_path, monkeypatch):
    path = photo(tmp_path / "in.png")
    options = ExportOptions(tmp_path / "out", format="png")
    barrier = Barrier(4)
    publish = batch.write_new

    def race(target, data):
        if target.name == "in_edited.png":
            barrier.wait(timeout=8)
        publish(target, data)

    monkeypatch.setattr(batch, "write_new", race)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(lambda _: next(export_images([path], options)), range(4))
        )
    assert all(r.status == "saved" for r in results)
    assert len({r.target for r in results}) == 4
    assert len(list(options.output.iterdir())) == 4
    assert len({r.target.read_bytes() for r in results}) == 1


def test_exclusive_fallback_and_failed_disk_write(tmp_path, monkeypatch):
    path = tmp_path / "photo.png"
    monkeypatch.setattr(
        publication.os, "link", Mock(side_effect=OSError(errno.ENOTSUP, "no links"))
    )
    publication.write_new(path, b"original")
    with pytest.raises(FileExistsError):
        publication.write_new(path, b"other")
    assert path.read_bytes() == b"original"
    monkeypatch.setattr(
        publication.os, "fsync", Mock(side_effect=[None, OSError("disk full")])
    )
    with pytest.raises(OSError, match="disk full"):
        publication.write_new(tmp_path / "next.png", b"photo")
    assert list(tmp_path.iterdir()) == [path]


def test_bad_input_and_bad_output_are_isolated(tmp_path):
    broken = tmp_path / "损坏.jpg"
    broken.write_bytes(b"not a photo")
    source = photo(tmp_path / "正常.png")
    paths = [broken, tmp_path / "missing.png", source]
    results = list(export_images(paths, ExportOptions(tmp_path)))
    assert [r.status for r in results] == ["failed", "failed", "saved"]
    assert all(result.message for result in results[:2])
    with pytest.raises(NotADirectoryError):
        list(export_images(paths, ExportOptions(broken)))


def test_large_photos_respect_decoder_warnings_and_hard_limit(tmp_path, monkeypatch):
    import warnings

    small = photo(tmp_path / "普通.jpg", size=(10, 10))
    large = photo(tmp_path / "大图.jpg", size=(40, 30))
    oversized = photo(tmp_path / "超限.jpg", size=(60, 40))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    options = ExportOptions(tmp_path / "输出", max_edge=15)
    with pytest.warns(Image.DecompressionBombWarning):
        allowed, rejected, last = export_images([large, oversized, small], options)
    assert allowed.status == "saved" and allowed.size == (15, 11)
    assert rejected.status == "failed" and "解码限制" in rejected.message
    assert last.status == "saved" and last.size == (10, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        rejected, last = export_images([large, small], options)
    assert rejected.status == "failed" and last.status == "saved"
    assert Image.MAX_IMAGE_PIXELS == 1000


def test_mixed_drop_keeps_valid_photos_and_reports_unsupported_paths(tmp_path):
    other = tmp_path / "text.txt"
    other.write_text("hello")
    source = photo(tmp_path / "photo.png")
    paths = gather_sources([other, source])
    results = list(export_images(paths, ExportOptions(tmp_path)))
    assert [r.status for r in results] == ["failed", "saved"]
    assert other.read_text() == "hello"


@pytest.mark.parametrize(
    "settings",
    [
        {"format": "gif"},
        {"quality": 0},
        {"quality": 101},
        {"max_edge": -1},
        {"suffix": "../file"},
        {"suffix": "\\foo"},
        {"suffix": "A:B"},
        {"automatic": True, "params": ColorGradingParams()},
    ],
)
def test_invalid_settings(tmp_path, settings):
    with pytest.raises(ValueError):
        ExportOptions(tmp_path, **settings)


def test_cancel_mid_decode_and_after_first_success(tmp_path, monkeypatch):
    paths = [photo(tmp_path / f"{i}.jpg") for i in range(3)]
    options = ExportOptions(tmp_path / "export")
    cancel = False
    started = []

    def read(path, limit):
        nonlocal cancel
        cancel = True
        return np.zeros((5, 5, 3), np.uint8), None

    with monkeypatch.context() as mp:
        mp.setattr(batch, "read_pixels", read)
        assert not list(
            export_images(
                paths, options, cancelled=lambda: cancel, started=started.append
            )
        )
    assert len(started) == 1 and not list(options.output.iterdir())
    cancel = False
    job = export_images(paths, options, cancelled=lambda: cancel)
    first = next(job)
    cancel = True
    assert not list(job) and first.target.exists()
    assert list(options.output.iterdir()) == [first.target]


@pytest.mark.parametrize("fmt", ["png", "webp", "jpg"])
def test_transparency_and_jpeg_matte(tmp_path, fmt):
    src = tmp_path / "透明.png"
    rgba = np.zeros((35, 60, 4), np.uint8)
    rgba[:, :, 0] = 255
    rgba[:, :20, 3] = 255
    rgba[:, 20:40, 3] = 128
    Image.fromarray(rgba).save(src)
    options = ExportOptions(tmp_path / "out", format=fmt, quality=98, max_edge=120)
    proof = preview(src, options)
    assert not options.output.exists()
    (result,) = export_images([src], options)
    assert result.size == (60, 35)
    actual = cv2.imdecode(np.fromfile(result.target, np.uint8), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(actual, proof)
    if fmt == "jpg":
        assert actual.shape[-1] == 3
        np.testing.assert_allclose(actual[15, 50], [255, 255, 255], atol=3)
        np.testing.assert_allclose(actual[15, 30], [127, 127, 255], atol=4)
    else:
        np.testing.assert_array_equal(actual[:, :, 3], rgba[:, :, 3])
    assert actual[15, 10, 2] > 250


@pytest.mark.parametrize(
    "edge,expected", [(0, (321, 651)), (111, (55, 111)), (1, (1, 1))]
)
def test_exif_rotation_and_metadata_removal(tmp_path, edge, expected):
    path = tmp_path / "portrait.jpg"
    exif = Image.Exif()
    exif[274] = 6
    exif[315] = "private"
    img = Image.new("RGB", (651, 321), "red")
    img.paste("blue", (0, 0, 300, 321))
    img.save(path, exif=exif)
    (result,) = export_images(
        [path], ExportOptions(tmp_path, format="png", max_edge=edge)
    )
    assert result.size == expected
    with Image.open(result.target) as loaded:
        assert not loaded.getexif() and loaded.size == expected
        if edge != 1:
            assert loaded.getpixel((0, 0))[2] > 244
            assert loaded.getpixel((0, loaded.height - 1))[0] > 244


def test_auto_and_fixed_recipe_match_editor_and_do_not_mutate_params(tmp_path):
    path = tmp_path / "ramp.png"
    ramp = np.tile(np.arange(40, 220, dtype=np.uint8)[None, :, None], (100, 1, 3))
    assert imwrite(path, ramp)
    params = ColorGradingParams(
        fade=0.13, tone_curve=[(0, 4), (128, 180), (255, 251)], grain=21
    )
    expected = ColorGradingEngine().apply_grading(ramp, params)
    fixed = ExportOptions(tmp_path, format="png", params=params)
    params.tone_curve.clear()
    (result,) = export_images([path], fixed)
    np.testing.assert_array_equal(imread(result.target), expected)
    (result,) = export_images(
        [path], ExportOptions(tmp_path, format="png", automatic=True)
    )
    assert np.ptp(imread(result.target)) > np.ptp(ramp)


def test_16bit_grayscale_and_multi_page_tiff(tmp_path):
    path = tmp_path / "gray.png"
    gray = np.array([[0, 32768, 65535]], np.uint16)
    Image.fromarray(gray).save(path)
    multi = tmp_path / "two.tiff"
    Image.new("RGB", (8, 7)).save(
        multi, save_all=True, append_images=[Image.new("RGB", (8, 7), "blue")]
    )
    first, second = export_images([path, multi], ExportOptions(tmp_path, format="png"))
    assert second.status == "failed"
    np.testing.assert_array_equal(imread(first.target)[0, :, 0], [0, 128, 255])


def test_cli_status_jsonl_and_recipe(tmp_path, capsys):
    src = photo(tmp_path / "input" / "test.png")
    out = tmp_path / "export"
    recipe = tmp_path / "recipe.json"
    grade = ColorGradingParams(exposure=-0.5)
    recipe.write_bytes(encode_recipe("测试", grade))
    args = [
        str(src.parent),
        "-o",
        str(out),
        "--format",
        "png",
        "--recipe",
        str(recipe),
        "--jsonl",
    ]
    assert main([*args, "--dry-run"]) == 0 and not out.exists()
    assert json.loads(capsys.readouterr().out)["status"] == "planned"
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    np.testing.assert_array_equal(
        imread(Path(result["target"])),
        ColorGradingEngine().apply_grading(imread(src), grade),
    )
    (src.parent / "bad.png").write_bytes(b"")
    assert main([*args, "--skip-existing"]) == 1
    assert main([*args, "--quality", "101"]) == 2
