import os

import pytest

from .gui import until

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def db(tmp_path, monkeypatch):
    from src.ai import image_retrieval

    monkeypatch.setattr(image_retrieval, "chromadb", None)
    monkeypatch.setattr(image_retrieval, "load_encoder", None)
    return image_retrieval.ImageIndexDatabase(tmp_path)


@pytest.fixture
def editor(app, tmp_path, monkeypatch, db):
    import numpy as np
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QMessageBox

    from src.core.recipes import RecipeStore
    from src.ui import recipe_bar
    from src.ui.main_window import MainWindow
    from src.utils import image_io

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
