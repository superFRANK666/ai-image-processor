import json

import numpy as np
import pytest

from src.ai import ColorGradingEngine, ColorGradingParams
from src.ai.tone import MAX_SAMPLES, auto_curve, curve_lut, histograms
from src.core.config import COLOR_PRESETS
from src.core.recipes import (
    MAX_BYTES,
    RecipeStore,
    encode_recipe,
    parse_clipboard,
    read_recipe,
    validate_params,
)


def test_recipe_round_trip_is_portable_and_non_destructive(tmp_path):
    grade = ColorGradingParams(
        exposure=0.149,
        split_tone_shadows=[16, 23, 99],
        tone_curve=[(0, 4), (77, 100), (255, 240)],
    )
    store = RecipeStore(tmp_path / "recipes")
    label = "日落/../A"
    store.save(label, grade)
    paths = list(store.folder.iterdir())
    assert len(paths) == 1 and paths[0].parent == store.folder
    with pytest.raises(FileExistsError):
        store.save("日落/../a", ColorGradingParams())
    assert store.load() == {label: grade}
    exported = tmp_path / "配方.json"
    exported.write_bytes(encode_recipe(label, grade))
    assert read_recipe(exported) == (label, grade)
    assert parse_clipboard(json.dumps(grade.to_dict())) == grade
    (store.folder / "broken.json").write_text("[")
    assert store.load() == {label: grade}
    store.delete(label)
    assert not store.load() and exported.exists()


@pytest.mark.parametrize("name", ["", "  ", "a\nb", "a" * 49, 18])
def test_names_are_bounded(name):
    with pytest.raises(ValueError):
        encode_recipe(name, ColorGradingParams())


@pytest.mark.parametrize(
    "field,value",
    [
        ("grain", True),
        ("fade", float("nan")),
        ("tint", float("inf")),
        ("exposure", -2.01),
        ("exposure", 10**400),
        ("contrast", 0.49),
        ("split_tone_balance", -101),
        ("split_tone_shadows", [0, 255, False]),
        ("split_tone_highlights", [255, 265, 0]),
        ("tone_curve", [[0, 1]]),
        ("tone_curve", [[0, 0], [0, 1], [255, 255]]),
        ("tone_curve", [[0, 0], [56, 1], [50, 0], [255, 255]]),
        ("tone_curve", [[0, 0], [255, 256]]),
        ("tone_curve", [[3, 0], [255, 255]]),
        ("tone_curve", [[i, i] for i in range(256)]),
        ("new_field", 0),
    ],
)
def test_invalid_grade_refused(field, value):
    values = ColorGradingParams().to_dict()
    values[field] = value
    with pytest.raises(ValueError):
        parse_clipboard(json.dumps(values))


def test_reject_corrupt_truncated_and_unknown_file_versions(tmp_path):
    path = tmp_path / "recipe.json"
    payload = encode_recipe("配方", ColorGradingParams())
    for invalid in (
        b"{",
        b"\xff",
        b"[" * 1200,
        b" " * (MAX_BYTES + 2) + payload,
        b'{"name":"again",' + payload[1:],
        payload.replace(b"v1", b"v9"),
    ):
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            read_recipe(path)


def test_presets_are_valid_and_shared():
    for values in COLOR_PRESETS.values():
        params = ColorGradingParams(**values)
        assert validate_params(params.to_dict()) == params


def test_histogram_channels_and_alpha():
    pixels = np.array([[[0, 0, 0], [129, 43, 97], [255, 255, 255]]], np.uint8)
    hist = histograms(pixels, np.array([[0, 128, 255]], np.uint8))
    assert hist.shape == (4, 256)
    assert hist[0, 0] == 0 and hist[0, 255] == 1
    assert hist[1, 97] == hist[2, 43] == hist[3, 129] == 1
    assert (hist.sum(axis=1) == 2).all()
    invisible = np.zeros((1, 3), np.uint8)
    assert auto_curve(histograms(pixels, invisible)[0]) is None


def test_bounded_sampling_is_repeatable_and_not_locked_to_stripes():
    image = np.zeros((1024, 1024, 3), np.uint8)
    image[:, ::2] = 255
    counts = histograms(image)
    np.testing.assert_array_equal(counts, histograms(image))
    assert counts[0].sum() == MAX_SAMPLES
    assert 0.49 < counts[0, 255] / MAX_SAMPLES < 0.51


def test_auto_stretches_with_outlier_protection():
    samples = np.arange(40, 220, dtype=np.uint8)
    points = auto_curve(np.bincount(samples, minlength=256))
    lut = curve_lut(points)
    assert lut[0] == 0 and lut[255] == 255
    assert lut[40] < 40 and lut[219] > 219
    assert np.all(lut[1:] >= lut[:-1])
    assert auto_curve(np.ones(256, int)) is None
    assert auto_curve(np.bincount([175] * 900, minlength=256)) is None


def test_curve_and_grain_are_stable_across_tiles():
    engine = ColorGradingEngine()
    image = np.full((55, 71, 3), 88, np.uint8)
    params = ColorGradingParams(tone_curve=[(0, 0), (88, 165), (255, 255)])
    assert np.all(engine.apply_grading(image, params) == 165)
    params.grain = 90
    full = engine.apply_grading(image, params)
    engine.tile_pixels = 71 * 8
    np.testing.assert_array_equal(engine.apply_grading(image, params), full)
    assert (image == 88).all() and full.std() > 2
    assert not np.array_equal(full[:8], full[8:16])
    checks = iter([False, False, True])
    with pytest.raises(InterruptedError):
        engine.apply_grading(image, params, cancelled=lambda: next(checks))
