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
    from src.ui import recipe_bar
    from src.core.recipes import RecipeStore

    monkeypatch.setattr(
        recipe_bar, "RecipeStore", lambda _: RecipeStore(tmp_path / "recipes")
    )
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


def test_curve_keyboard_auto_and_history(app, editor):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    ramp = np.tile(np.arange(40, 220, dtype=np.uint8)[None, :, None], (60, 1, 3))
    editor._opened(ramp, "ramp.png")
    panel = editor.color_panel
    graph = panel.tone.graph
    assert panel.tone.auto_button.isEnabled()
    QTest.mouseClick(graph, Qt.LeftButton, pos=graph._location(80, 125).toPoint())
    assert len(graph.curve()) == 3
    x, y = graph.curve()[1]
    QTest.keyClick(graph, Qt.Key_Up)
    assert graph.curve()[1] == (x, y + 1)
    until(app, lambda: editor._current_params and editor.thread is None)
    assert editor._current_params.tone_curve == graph.curve()
    original_curve = graph.curve()
    QTest.keyClick(graph, Qt.Key_Delete)
    until(app, lambda: editor._current_params.tone_curve is None)
    editor.undo()
    assert graph.curve() == original_curve
    editor.redo()
    assert graph.curve() is None
    panel.tone.auto_button.click()
    until(app, lambda: editor._current_params.tone_curve)
    assert np.ptp(editor.current_image) > np.ptp(ramp)
    panel.tone.mode.setCurrentIndex(1)
    editor.grab()
    editor.reset_image()
    assert graph.curve() is None and graph.show_rgb


def test_recipe_controls_preserve_curve_and_precision(
    app, editor, tmp_path, monkeypatch
):
    from PySide6.QtWidgets import QFileDialog, QInputDialog
    from src.core.recipes import RecipeStore, read_recipe

    bar = editor.color_panel.recipes
    bar.store = RecipeStore(tmp_path / "private")
    grade = ColorGradingParams(
        exposure=0.125,
        temperature=-14.3,
        split_tone_shadows=[30, 28, 1],
        tone_curve=[(0, 4), (64, 81), (255, 220)],
    )
    editor.apply_color_grading(grade)
    until(app, lambda: editor.thread is None)
    assert editor.color_panel.get_params() == grade
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("秋天", True))
    bar._save()
    assert bar.store.load() == {"秋天": grade}
    exported = tmp_path / "recipe.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(exported), ""))
    bar._export()
    assert read_recipe(exported) == ("recipe", grade)
    editor.reset_image()
    bar._apply(bar.combo.findText("我的 · 秋天"))
    until(app, lambda: editor.thread is None)
    assert editor._current_params == grade
    editor.color_panel._copy_params()
    editor.reset_image()
    editor.color_panel._paste_params()
    until(app, lambda: editor.thread is None)
    assert editor._current_params == grade
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(exported), ""))
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("新配方", True))
    bar._import()
    until(app, lambda: editor.thread is None)
    assert bar.store.load()["新配方"] == grade
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a: ("新配方", True))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    bar._delete()
    assert bar.store.load() == {"秋天": grade}


@pytest.fixture
def export_dialog(app, editor):
    from src.ui.batch_dialog import BatchDialog

    editor.apply_color_grading(ColorGradingParams(exposure=1))
    until(app, lambda: editor.thread is None)
    dialog = BatchDialog(editor)
    dialog.show()
    yield dialog
    dialog.reject()
    until(app, lambda: dialog.worker is None and not dialog.isVisible())
    dialog.deleteLater()
    app.sendPostedEvents(None, QEvent.DeferredDelete)


def test_gui_export_retry_preserves_original_and_history(
    app, editor, tmp_path, export_dialog
):
    from pathlib import Path

    dialog = export_dialog
    src = Path(editor.current_file_path)
    before = src.read_bytes()
    broken = tmp_path / "坏图.png"
    broken.write_bytes(b"corrupt")
    dialog.add_inputs([src, src, broken])
    until(app, lambda: dialog.proof.frame is not None)
    assert dialog.queue.rowCount() == 2
    assert dialog.grade.currentData() == editor._current_params
    dialog.resize(760, 510)
    dialog.format.setCurrentIndex(dialog.format.findData("png"))
    assert not dialog.quality.isEnabled()
    dialog.grab()
    dialog.start_btn.click()
    until(app, lambda: not dialog._busy)
    target = dialog.queue.results[src].target
    assert dialog.queue.results[broken].status == "failed"
    np.testing.assert_array_equal(image_io.imread(target), editor.current_image)
    assert src.read_bytes() == before and editor.isWindowModified()
    assert dialog.retry_btn.isVisible()
    broken.write_bytes(before)
    dialog.retry_btn.click()
    until(app, lambda: not dialog._busy)
    assert not dialog.queue.unfinished() and not dialog.retry_btn.isVisible()
    assert len(list(target.parent.iterdir())) == 2
    assert len(editor._history_stack) == 1 and editor.current_file_path == str(src)


@pytest.mark.parametrize("close", [False, True])
def test_export_cancel_and_dialog_close(
    app, editor, export_dialog, tmp_path, monkeypatch, close
):
    from pathlib import Path
    from src.core import batch

    dialog = export_dialog
    entered, release = threading.Event(), threading.Event()
    real_read = batch._read

    def wait_for_read(*args):
        entered.set()
        release.wait(3)
        return real_read(*args)

    src = Path(editor.current_file_path)
    dialog._replace([src])
    dialog._timer.stop()
    monkeypatch.setattr(batch, "_read", wait_for_read)
    dialog.start_btn.click()
    until(app, entered.is_set)
    if close:
        assert not dialog.close()
    else:
        dialog.stop_btn.click()
    assert dialog.isVisible()
    release.set()
    until(app, lambda: dialog.worker is None)
    assert dialog.isVisible() != close
    assert dialog.queue.unfinished() == [src]
    assert not list((tmp_path / "导出").iterdir())


def test_queued_export_waits_for_preview_and_ignores_old_settings(
    app, editor, export_dialog, monkeypatch
):
    from pathlib import Path
    from src.ui import batch_queue

    dialog = export_dialog
    entered, release = threading.Event(), threading.Event()
    real_preview = batch_queue.preview
    requests = []

    def wait_for_preview(path, options, limit):
        requests.append(options.format)
        entered.set()
        release.wait(3)
        return real_preview(path, options, limit)

    monkeypatch.setattr(batch_queue, "preview", wait_for_preview)
    src = Path(editor.current_file_path)
    dialog._replace([src])
    until(app, entered.is_set)
    for _ in range(3):
        dialog.format.setCurrentIndex(2)
        dialog.format.setCurrentIndex(1)
    dialog.start_btn.click()
    assert dialog._busy and dialog.worker.kind == "preview"
    release.set()
    until(app, lambda: not dialog._busy)
    assert dialog.queue.results[src].target.suffix == ".png"
    until(app, lambda: dialog.proof.frame is not None)
    assert requests == ["jpg", "png"]


def test_multi_drop_and_shortcut_do_not_replace_dirty_edits(app, editor, monkeypatch):
    from pathlib import Path

    from PySide6.QtCore import QUrl

    action = Mock()
    monkeypatch.setattr(editor, "batch_export", action)
    editor.setWindowModified(True)
    paths = [editor.current_file_path, editor.current_file_path + ".jpg"]
    event = Mock()
    event.mimeData.return_value.urls.return_value = [
        QUrl.fromLocalFile(p) for p in paths
    ]
    editor.dropEvent(event)
    action.assert_called_once()
    # QUrl uses '/' on Windows as well. Check path identity and order.
    assert [Path(p) for p in action.call_args.args[0]] == [Path(p) for p in paths]
    action.reset_mock()
    editor.batch_action.trigger()
    action.assert_called_once_with()
    assert editor.isWindowModified()
