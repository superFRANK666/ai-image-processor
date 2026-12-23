"""Run inside the installed GUI, using only temporary documents."""

import json
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory


def exercise(window):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    try:
        result = check(window, app)
        print(json.dumps(result), flush=True)
        window.setWindowModified(False)
        window.close()
        app.exit(0)
    except Exception:
        traceback.print_exc()
        app.exit(1)


def check(window, app):
    import numpy as np

    from src.ai import ColorGradingParams
    from src.core.camera_probe import scene
    from src.core.model_status import FILES, report
    from src.ui.model_status_dialog import ModelStatusDialog
    from src.utils.image_io import imread, imwrite

    def wait(ready):
        deadline = time.monotonic() + 100
        while not ready():
            app.processEvents()
            time.sleep(0.01)
            if time.monotonic() > deadline:
                raise TimeoutError(window.statusbar.currentMessage())

    assert window.isVisible()
    assert window.tabs.count() == 4
    for index in (1, 2, 3, 0):
        window.workspaces.nav.button(index).click()
        app.processEvents()
        assert window.tabs.currentIndex() == index and not window.grab().isNull()
    window.workspaces.theme_button.click()
    wait(lambda: window.image_db is not None)
    assert window.image_db.collection is not None, "Persistent library unavailable"
    with TemporaryDirectory() as folder:
        source = str(Path(folder) / "测试.png")
        target = str(Path(folder) / "输出.png")
        pixels = scene()
        assert imwrite(source, pixels)
        window.load_image(source)
        wait(lambda: window.thread is None)
        assert np.array_equal(pixels, window.current_image)
        window.apply_color_grading(ColorGradingParams(exposure=0.4))
        wait(lambda: window.thread is None)
        assert not np.array_equal(pixels, window.current_image)
        window._save(target, copy=True)
        wait(lambda: window.thread is None)
        assert np.array_equal(imread(target), window.current_image)
        window.undo()
        wait(lambda: window.thread is None)
        assert np.array_equal(pixels, window.current_image)
    result = report(list(FILES), probe_camera=True)
    dialog = ModelStatusDialog(result, window)
    assert "launch.py" in dialog.command and "--models --only" in dialog.command
    dialog.reject()
    probes = result["models"]
    for row in probes:
        print(row["key"], row["probe"], flush=True)
        assert row["probe"]["state"] == "passed", row
    return {"desktop": "passed", "models": [row["probe"] for row in probes]}
