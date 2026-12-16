import json
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog

from src.ai.library_filters import LibraryQuery

from .gui import until


def test_filter_round_trip_and_missing_metadata():
    query = LibraryQuery.parse("晚霞 山谷 [横图] [暗调] #ff6400")
    assert query.text == "晚霞 山谷"
    assert query.with_option("tone", "明亮") == "晚霞 山谷 [横图] [明亮] #FF6400"
    assert LibraryQuery.parse("A#ff0012.png #f00").filtered is False
    assert LibraryQuery.parse("[横图] [竖图]").shape == "竖图"
    row = {"width": 8, "height": 6, "brightness": 50}
    for invalid in (None, "", "[]", [[8, 70]], [[999, 20, 0]], "not JSON"):
        assert query.match({**row, "dominant_colors": invalid}) is None
    assert query.match({**row, "dominant_colors": [[0, 100, 255]]}) == pytest.approx(1)
    assert query.match({**row, "dominant_colors": [[255, 100, 0]]}) is None
    assert LibraryQuery.parse("[方图]").match({}) is None
    assert LibraryQuery.parse("[低饱和]").match({"saturation": 15}) == 1


@pytest.fixture(params=["memory", "chroma"])
def library(tmp_path, monkeypatch, request):
    from src.ai import image_retrieval

    persistent = request.param == "chroma"
    if persistent:
        pytest.importorskip("chromadb")
    monkeypatch.setattr(image_retrieval, "load_encoder", None)
    db = image_retrieval.ImageIndexDatabase(tmp_path, memory_only=not persistent)
    assert (db.collection is not None) == persistent
    return db


def add(db, key, *, score=0.3, color=(0, 0, 255), space="clip", **values):
    metadata = {
        "path": key + ".jpg",
        "group": "相册",
        "brightness": 60.0,
        "contrast": 95.0,
        "width": 30,
        "height": 20,
        "dominant_colors": json.dumps([color]),
        **values,
    }
    if space:
        metadata["feature_space"] = space
    vector = np.zeros(512, np.float32)
    vector[0] = score
    vector[-1] = np.sqrt(1 - score**2)
    if db.collection is None:
        db.memory_index.append({"id": key, "metadata": metadata, "embedding": vector})
    else:
        db.collection.upsert(
            ids=[key], metadatas=[metadata], embeddings=[vector.tolist()]
        )


def test_rank_color_across_pages_without_models(library, monkeypatch):
    db = library
    monkeypatch.setenv("AIP_LOW_MEMORY", "1")
    init = Mock(side_effect=AssertionError("Unexpected model load"))
    monkeypatch.setattr(db.feature_extractor, "_init_model", init)
    db.add_group("相册")
    add(db, "a", color=(10, 40, 220))
    for n in range(66):
        add(db, f"b{n}", color=(255, 0, 0))
    add(db, "c")
    add(db, "d", group="其他")
    add(db, "e", height=45)
    rows = db.search_by_text("#FF0000 [横图] [暗调]", top_k=2, group="相册")
    assert [r["id"] for r in rows] == ["c", "a"]
    assert all(r["match_type"] == "filter" for r in rows)
    assert db.search_by_text("[明亮]") == []
    assert db.search_by_text("[竖图]")[0]["id"] == "e"
    assert db.search_by_text("d [横图]", top_k=1)[0]["id"] == "d"
    init.assert_not_called()


def test_consistent_semantic_scores_filter_groups_and_legacy_vectors(library):
    db = library
    model = db.feature_extractor
    model._model_init_attempted = True
    model._is_multilingual = True
    model.model = Mock()
    vector = np.zeros(512, np.float32)
    vector[0] = 3
    model.model.encode.return_value = vector
    add(db, "a", score=0.4, color=(255, 0, 0))
    add(db, "b", score=0.19)
    add(db, "c", score=0.31, space=None)
    add(db, "d", score=1.0, space=None)
    add(db, "e", score=0.75, space="traditional")
    add(db, "f", score=0.5, group="其他")
    rows = db.search_by_text("花朵", group="相册")
    assert [r["id"] for r in rows] == ["a", "c"]
    assert [r["similarity"] for r in rows] == pytest.approx([0.4, 0.31])
    assert db.search_by_text("花朵")[0]["id"] == "f"
    filtered = db.search_by_text("花朵 #FF0000", group="相册")
    assert [r["id"] for r in filtered] == ["c"]
    assert filtered[0]["semantic_similarity"] == pytest.approx(0.31)
    model.model.encode.assert_called_with("花朵")
    model.model.encode.return_value = np.full(512, np.nan)
    assert db.search_by_text("花朵") == []
    assert db.search_by_text("a.jpg")[0]["match_type"] == "name"


def test_search_similar_uses_compatible_vectors_and_filters(library):
    db = library
    db.add_group("相册")
    image = np.full((20, 20, 3), 72, np.uint8)
    key = db.add_image("方图.jpg", image, group="相册")
    db.add_image("另一张.jpg", image, group="其他")
    add(db, "unrelated", space="clip")
    criteria = {"$and": [{"group": "相册"}, {"width": {"$gte": 12}}]}
    rows = db.search_similar(image, filter_criteria=criteria)
    assert [r["id"] for r in rows] == [key]
    assert rows[0]["similarity"] == pytest.approx(1)
    assert db.search_by_text("方图 [方图]")[0]["id"] == key


def test_rebuild_does_not_replace_failed_semantic_features(library, monkeypatch):
    db = library
    add(db, "old", score=0.55)
    image = np.full((30, 30, 3), 123, np.uint8)
    monkeypatch.setattr("src.ai.image_retrieval.imread_safe", lambda path: image)
    extractor = db.feature_extractor
    extractor._model_init_attempted = True
    extractor.model = extractor.image_model = Mock()
    extractor.image_model.encode.side_effect = RuntimeError("CPU error")
    assert db.rebuild_all_indexes() == 0
    assert db.get_image_count() == 1
    assert db.get_all_images()[0]["metadata"]["feature_space"] == "clip"


def test_menu_filters_and_group_changes_use_current_query(app, editor, db, monkeypatch):
    editor._deferred_init()
    until(app, lambda: editor.image_db is not None)
    db.add_group("其他")
    db.add_image(editor.current_file_path, editor.current_image)
    panel = editor.library_panel
    editor.tabs.setCurrentWidget(panel)
    editor.resize(900, 600)
    app.processEvents()
    assert panel.search_input.width() > 180
    assert panel.search_btn.geometry().bottom() < panel.group_combo.geometry().top()
    panel.refresh()
    button = panel.filter_btn
    button._populate()
    action = next(a for a in button.menu().actions() if a.text() == "横图")
    action.trigger()
    until(app, lambda: editor.thread is None)
    assert len(panel._thumbnails) == 1
    monkeypatch.setattr(QColorDialog, "getColor", lambda *args: QColor("#0033FF"))
    button._pick()
    until(app, lambda: editor.thread is None)
    assert panel.search_input.text() == "[横图] #0033FF"
    assert not panel._thumbnails
    button._set("color", "")
    until(app, lambda: editor.thread is None)
    assert len(panel._thumbnails) == 1
    panel.group_combo.setCurrentText("其他")
    until(app, lambda: editor.thread is None)
    assert not panel._thumbnails
    button._reset()
    assert not panel.search_input.text()


def test_style_fallback_labels_bgr_correctly_and_handles_bright_images(db):
    from src.ai import StyleAnalyzer

    analyzer = StyleAnalyzer(db.feature_extractor)
    snow = np.full((24, 32, 3), 235, np.uint8)
    assert "minimalist" in analyzer.analyze(snow).style_tags
    snow[:, :] = (7, 50, 210)
    assert "RGB(210, 50, 7)" in analyzer.analyze(snow).to_string()


@pytest.mark.parametrize("bins", [64, 256])
def test_vectorized_texture_preserves_each_neighbor_bit(db, bins):
    extractor = db.feature_extractor
    small = np.random.default_rng(37).integers(0, 6, (20, 19), dtype=np.uint8)
    codes = []
    for y in range(1, len(small) - 1):
        for x in range(1, small.shape[1] - 1):
            tile = small[y - 1 : y + 2, x - 1 : x + 2].ravel()
            code = 0
            for i in (0, 1, 2, 5, 8, 7, 6, 3):
                code = code * 2 + int(tile[i] >= tile[4])
            codes.append(code)
    expected, _ = np.histogram(codes, bins=bins, range=(0, 256))
    expected = expected.astype(np.float32) / (expected.sum() + 1e-6)
    np.testing.assert_array_equal(
        extractor._compute_lbp_histogram(small, bins), expected
    )


def test_palette_is_repeatable_on_flat_and_multicolor_photos(db):
    palette = db.feature_extractor._extract_dominant_colors
    image = np.full((100, 100, 3), (200, 10, 8), np.uint8)
    assert palette(image) == [(200, 10, 8)]
    image[:32] = (0, 254, 0)
    image[:10] = (14, 10, 230)
    assert palette(image) == [(200, 10, 8), (0, 254, 0), (14, 10, 230)]
    rng = np.random.default_rng(219)
    photo = rng.integers(0, 256, (190, 100, 3), dtype=np.uint8)
    assert palette(photo, k=3) == palette(photo, k=3)


def test_light_session_reimport_preserves_semantic_embedding(library, monkeypatch):
    from src.ai import ImageFeatureExtractor

    db = library
    extractor = db.feature_extractor
    extractor._model_init_attempted = True
    extractor.model = extractor.image_model = Mock()
    extractor.image_model.encode.return_value = np.arange(512, dtype=np.float32)
    image = np.zeros((32, 48, 3), np.uint8)
    key = db.add_image("海边.png", image)
    db.update_image_metadata(key, {"name": "海边假日"})
    before = db.get_all_images()[0]["embedding"].copy()
    monkeypatch.setenv("AIP_NO_AI", "1")
    db.feature_extractor = ImageFeatureExtractor()
    assert db.add_image("海边.png", image, group="假期") == key
    row = db.get_all_images()[0]
    np.testing.assert_array_equal(row["embedding"], before)
    assert row["metadata"]["feature_space"] == "clip"
    assert row["metadata"]["name"] == "海边假日"
    assert row["metadata"]["group"] == "假期"
