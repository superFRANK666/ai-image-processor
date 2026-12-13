import os
import time
import threading
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QMessageBox
from src.ai import ColorGradingParams, ColorGradingEngine, NLPColorParser
from src.ai import image_retrieval
from src.ui.main_window import MainWindow
from src.utils import image_io


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


def until(app, predicate):
    end = time.monotonic() + 6
    while not predicate():
        app.processEvents()
        time.sleep(0.005)
        assert time.monotonic() < end


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(image_retrieval, "chromadb", None)
    monkeypatch.setattr(image_retrieval, "load_encoder", None)
    return image_retrieval.ImageIndexDatabase(tmp_path)


@pytest.fixture
def editor(app, tmp_path, monkeypatch, db):
    monkeypatch.setattr(MainWindow, "_create_image_db", lambda self: db)
    window = MainWindow()
    window.show()
    path = tmp_path / "原图.png"
    assert image_io.imwrite(path, np.full((48, 80, 3), 63, np.uint8))
    window.load_image(str(path))
    until(app, lambda: window.thread is None)
    assert window.current_image is not None
    yield window
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Discard)
    window.close()
    until(app, lambda: not window.isVisible())
    window.deleteLater()
    app.sendPostedEvents(None, QEvent.DeferredDelete)


def test_atomic_save(tmp_path, monkeypatch):
    path = tmp_path / "中文.png"
    path.write_bytes(b"original")
    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("disk full")))
    assert not image_io.imwrite(path, np.zeros((4, 4, 3), np.uint8))
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_save_failure_does_not_change_destination(app, editor, tmp_path, monkeypatch):
    old = editor.current_file_path
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    editor._save(str(tmp_path / "bad.xyz"))
    until(app, lambda: editor.thread is None)
    assert editor.current_file_path == old
    warning.assert_called_once()


def test_latest_grade_and_history(app, editor):
    assert not editor._history_stack
    original = editor.original_image
    for i in range(101):
        editor.apply_color_grading(ColorGradingParams(exposure=i / 100))
    until(app, lambda: editor.thread is None)
    assert editor._current_params.exposure == 1
    assert len(editor._history_stack) == 1
    result = editor.current_image
    assert result.mean() > original.mean()
    editor.undo()
    assert editor.current_image is original
    assert not editor._history_stack
    editor.redo()
    assert editor.current_image is result
    editor.color_panel.reset_btn.click()
    assert editor.current_image is original
    editor.undo()
    assert editor.current_image is result
    editor.compare_btn.trigger()
    editor.image_viewer.image_label.set_zoom(10)
    editor.grab()
    editor._opened(np.zeros((8, 7, 3), np.uint8), "new.png")
    assert not editor.compare_btn.isChecked()
    assert not editor._history_stack and not editor._redo_stack


def test_exit_while_running(app, editor):
    release = threading.Event()
    callback = Mock()
    editor._start(lambda: release.wait(4), callback, "测试")
    assert not editor.close()
    release.set()
    until(app, lambda: not editor.isVisible())
    callback.assert_not_called()


def test_import_search(app, editor, db):
    editor._deferred_init()
    until(app, lambda: editor.image_db is not None)
    editor.index_folder(str(os.path.dirname(editor.current_file_path)))
    until(app, lambda: editor.thread is None)
    assert db.get_image_count() == 1
    editor.search_library("原图")
    until(app, lambda: editor.thread is None)
    thumb = editor.library_panel._thumbnails[0]
    until(app, lambda: not thumb.img_label.pixmap().isNull())


def test_library_reimport_preserves_name_and_excludes_groups(db):
    db.add_group("分组")
    image = np.full((32, 32, 3), 100, np.uint8)
    key = db.add_image("照片.png", image, group="分组")
    db.update_image_metadata(key, {"name": "日落"})
    db.add_image("照片.png", image, group="分组")
    assert db.get_image_count() == 1
    assert db.search_by_name("日落")[0]["id"] == key
    assert len(db.search_similar(image)) == 1
    assert len(db.get_all_images()) == 1
    db.delete_group("分组")
    assert db.get_images_by_group("默认")[0]["id"] == key


def test_dehaze_and_reference_limits():
    image = np.zeros((32, 64, 3), np.uint8)
    image[:, :, 0] = 255
    engine = ColorGradingEngine()
    with np.errstate(all="raise"):
        params = engine.extract_color_params(image)
        assert -100 <= params.temperature <= 100
        assert 0.5 <= params.contrast <= 2
        out = engine.apply_grading(image, ColorGradingParams(dehaze=100, vignette=100))
        assert out.shape == image.shape


def test_llm_adapter():
    parser = NLPColorParser(use_llm=False)
    parser.use_llm = True
    parser.llm_analyzer = Mock(spec=["analyze_sync"])
    parser.llm_analyzer.analyze_sync.return_value = {
        "is_color_related": True,
        "parameters": {"temperature": 33},
    }
    assert parser.parse("暖调").temperature == 33


def test_offline_mesh(monkeypatch):
    from src.ai import agi_camera

    monkeypatch.setattr(agi_camera, "HAS_TRANSFORMERS", False)
    generator = agi_camera.Image3DGenerator(use_gpu=False)
    mesh = generator.generate_3d_mesh(
        np.zeros((1, 500, 3), np.uint8), mesh_resolution=32
    )
    assert mesh.faces.max() < len(mesh.vertices)
    assert np.isfinite(mesh.normals).all()
    assert np.isfinite(mesh.vertices).all()


def test_clip_separate_encoders(db, monkeypatch):
    vision, text = Mock(), Mock()
    vision.encode.return_value = np.ones(512, dtype=np.float32)
    factory = Mock(side_effect=[vision, text])
    monkeypatch.setattr(image_retrieval, "load_encoder", factory)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    extractor = db.feature_extractor
    extractor.local_model_path = "clip-ViT-B-32-multilingual-v1"
    extractor._extract_semantic_embedding(np.zeros((10, 10, 3), np.uint8))
    assert extractor.model is text
    vision.encode.assert_called_once()
    text.encode.assert_not_called()
    assert all(call.kwargs["local_files_only"] for call in factory.call_args_list)
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_copy_paste(app, editor):
    editor.process_text_command("暖调")
    until(app, lambda: editor.thread is None)
    assert editor._current_params.temperature > 0
    editor.color_panel._copy_params()
    editor._opened(np.zeros((10, 20, 3), np.uint8), "second.png")
    editor.color_panel._paste_params()
    until(app, lambda: editor.thread is None)
    assert editor._current_params.temperature > 0
    app.clipboard().setText('{"temperature": 900}')
    editor.color_panel._paste_params()
    assert editor.thread is None


def test_cpu_animation_and_gif(tmp_path):
    from PIL import Image
    from src.ai import Image3DGenerator, Animation3DRenderer

    image = np.zeros((24, 24, 3), np.uint8)
    image[:, :, 2] = 255
    mesh = Image3DGenerator(use_gpu=False).generate_3d_mesh(image, mesh_resolution=16)
    renderer = Animation3DRenderer(100, 100)
    renderer.use_open3d = False
    frames = renderer.render_rotation_frames(mesh, 4)
    assert len(frames) == 4 and frames[0][50, 50, 2] > 0
    path = tmp_path / "旋转.gif"
    renderer.export_gif(frames, str(path), fps=10)
    with Image.open(path) as gif:
        assert gif.n_frames >= 2
        assert gif.info["duration"] == 100
        assert gif.convert("RGB").getpixel((50, 50))[0] > 0


def test_cancel_import(app, editor, db, monkeypatch):
    editor._deferred_init()
    until(app, lambda: editor.image_db is not None)
    entered = threading.Event()
    release = threading.Event()

    def slow_add(*args, **kwargs):
        entered.set()
        release.wait(3)

    add = Mock(side_effect=slow_add)
    monkeypatch.setattr(db, "add_image", add)
    editor.import_images(["1.png", "2.png"])
    until(app, entered.is_set)
    editor.cancel_btn.click()
    release.set()
    until(app, lambda: editor.thread is None)
    assert add.call_count == 1
    assert editor.library_panel.isEnabled()


def test_dirty_edits_survive_cancel_and_clear_after_save(
    app, editor, tmp_path, monkeypatch
):
    editor.apply_color_grading(ColorGradingParams(exposure=0.5))
    until(app, lambda: editor.thread is None)
    assert editor.isWindowModified()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Cancel)
    editor.load_image(editor.current_file_path)
    assert editor.thread is None
    assert not editor.close()
    editor._save(str(tmp_path / "调整.png"))
    until(app, lambda: editor.thread is None)
    assert not editor.isWindowModified()
    editor.undo()
    assert editor.isWindowModified()
    editor.redo()
    assert not editor.isWindowModified()


@pytest.mark.parametrize("picker", [True, False])
def test_dialog_search_ignores_stale_results(app, editor, db, monkeypatch, picker):
    from src.ui.image_picker_dialog import ImagePickerDialog
    from src.ui.library_manager_dialog import LibraryManagerDialog

    running, release = threading.Event(), threading.Event()

    def search(query, top_k):
        if query == "first":
            running.set()
            release.wait(3)
        return [
            {"path": editor.current_file_path, "metadata": {"name": query}, "id": query}
        ]

    monkeypatch.setattr(db, "search_by_text", search)
    dialog = (ImagePickerDialog if picker else LibraryManagerDialog)(db)
    dialog.show()
    accepted = []
    dialog.search.completed.connect(accepted.append)
    dialog.search_input.setText("first")
    dialog._on_search()
    until(app, running.is_set)
    dialog.search_input.setText("second")
    dialog._on_search()
    release.set()
    until(app, lambda: len(accepted) > 0)
    assert [row[0]["id"] for row in accepted] == ["second"]
    dialog.reject()
    dialog.deleteLater()
