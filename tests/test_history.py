from unittest.mock import Mock

import numpy as np
from PySide6.QtWidgets import QMessageBox

from src.ai import ColorGradingParams
from src.core.history import EditStack, GradeStep

from .gui import until


def test_frame_budget_is_separate_from_edit_count():
    image = np.zeros((40, 80, 3), np.uint8)
    stack = EditStack(4, image.nbytes)
    stack.push(GradeStep(image, None))
    for n in range(3):
        stack.push(GradeStep(image.copy(), ColorGradingParams(grain=n)))
    assert len(stack) == 4
    assert stack[0].image is image
    assert stack[1].image is stack[2].image is None
    assert stack[3].image is not None
    stack.push(GradeStep(image.copy(), ColorGradingParams(grain=3)))
    assert [s.params.grain for s in stack] == [0, 1, 2, 3]
    assert sum(s.image.nbytes for s in stack if s.image is not None) == image.nbytes
    stack.clear()
    assert not stack


def test_jump_and_replay_only_requested_frame(app, editor, tmp_path, monkeypatch):
    editor._history_stack.max_bytes = editor._redo_stack.max_bytes = 0
    frames = [editor.original_image]
    grades = [
        ColorGradingParams(grain=33, temperature=10),
        ColorGradingParams(tone_curve=[(0, 0), (84, 104), (255, 255)]),
        ColorGradingParams(exposure=1),
    ]
    for grade in grades:
        editor.apply_color_grading(grade)
        until(app, lambda: editor.thread is None)
        frames.append(editor.current_image)
        if grade == grades[0]:
            editor._save(str(tmp_path / "saved.png"))
            until(app, lambda: editor.thread is None)

    engine = editor.model_manager.get_model("color_engine")
    render = Mock(wraps=engine.apply_grading)
    monkeypatch.setattr(engine, "apply_grading", render)
    assert editor.history_btn.isEnabled()
    editor.history_menu.aboutToShow.emit()
    actions = editor.history_menu.actions()
    assert len(actions) == 4 and "原图" in actions[0].text()
    assert "已保存" in actions[1].text() and "曲线" in actions[2].text()
    assert actions[3].isChecked() and not actions[3].isEnabled()
    actions[1].trigger()
    until(app, lambda: editor.thread is None)
    assert render.call_count == 1
    np.testing.assert_array_equal(editor.current_image, frames[1])
    assert editor.current_image is not frames[1] and not editor.isWindowModified()
    assert editor.color_panel.get_params() == grades[0]
    editor._show_history()
    editor.history_menu.actions()[3].trigger()
    until(app, lambda: editor.thread is None)
    assert render.call_count == 2 and editor.isWindowModified()
    np.testing.assert_array_equal(editor.current_image, frames[3])
    editor.undo()
    until(app, lambda: editor.thread is None)
    assert editor._current_params == grades[1]
    editor.undo()
    until(app, lambda: editor.thread is None)
    assert not editor.isWindowModified()
    editor.undo()
    assert editor.current_image is editor.original_image
    editor.redo()
    until(app, lambda: editor.thread is None)
    np.testing.assert_array_equal(editor.current_image, frames[1])
    assert not editor.isWindowModified()


def test_failed_replay_preserves_history_and_current_edit(app, editor, monkeypatch):
    editor._history_stack.max_bytes = 0
    for n in (0.5, 1):
        editor.apply_color_grading(ColorGradingParams(exposure=n))
        until(app, lambda: editor.thread is None)
    image = editor.current_image
    previous = list(editor._history_stack)
    engine = editor.model_manager.get_model("color_engine")
    warn = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warn)
    with monkeypatch.context() as context:
        context.setattr(engine, "apply_grading", Mock(side_effect=MemoryError("OOM")))
        editor.undo()
        until(app, lambda: editor.thread is None)
    warn.assert_called_once()
    assert editor.current_image is image and editor.isWindowModified()
    assert list(editor._history_stack) == previous
    assert not editor._redo_stack
    editor.undo()
    until(app, lambda: editor.thread is None)
    assert editor._current_params.exposure == 0.5


def test_saved_recipe_recoverable_after_branch(app, editor, tmp_path):
    assert not editor.history_btn.isEnabled()
    editor.apply_color_grading(ColorGradingParams(temperature=-8))
    until(app, lambda: editor.thread is None)
    editor._save(str(tmp_path / "saved.png"))
    until(app, lambda: editor.thread is None)
    saved = editor.current_image
    editor.undo()
    editor.apply_color_grading(ColorGradingParams(temperature=8))
    until(app, lambda: editor.thread is None)
    assert not editor._redo_stack and editor.isWindowModified()
    editor._show_history()
    restore = editor.history_menu.actions()[-1]
    assert "恢复上次保存" in restore.text()
    restore.trigger()
    until(app, lambda: editor.thread is None)
    assert not editor.isWindowModified()
    np.testing.assert_array_equal(editor.current_image, saved)
    editor.undo()
    assert editor._current_params.temperature == 8
    editor._opened(saved, "other.png")
    assert not editor.history_btn.isEnabled() and editor._saved_params is None
    assert not editor._history_stack and not editor._redo_stack
