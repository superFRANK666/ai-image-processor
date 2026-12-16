import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src import models
from src.ai import agi_camera
from src.ai.sam2_predictor import Sam2Predictor
from src.core import camera_probe, model_status
from src.utils.model_download import model_spec

from .gui import until


@pytest.fixture
def predictor(monkeypatch):
    predictor = Mock()
    masks = np.zeros((4, 48, 80), bool)
    masks[0, 10:30, 5:42] = True
    masks[1, 10:38, 16:60] = True
    masks[2] = masks[0]
    predictor.predict.return_value = masks, np.array([0.42, 0.75, 0.3, 0.94]), None

    def load(segmenter):
        segmenter.predictor = predictor

    monkeypatch.setattr(agi_camera.ObjectSegmenter, "_load_model", load)
    return predictor


@pytest.mark.parametrize("backend", ["mobile-sam", "sam2"])
def test_candidates_are_ranked_bounded_and_reused(predictor, backend):
    image = np.zeros((480, 800, 3), np.uint8)
    segmenter = agi_camera.ObjectSegmenter(use_gpu=False, max_size=80, backend=backend)
    segmenter.set_image(image)
    best = segmenter.segment_with_box(20, 30, 500, 400)
    assert best.shape == image.shape[:2] and best[200, 550] == 255
    assert segmenter.candidate_count == 2
    assert all(m.shape == (48, 80) for m in segmenter._candidates)
    assert segmenter.candidate(1)[200, 550] == 0
    np.testing.assert_array_equal(segmenter.candidate(0), best)
    predictor.set_image.assert_called_once()
    predictor.predict.assert_called_once()
    np.testing.assert_array_equal(
        predictor.predict.call_args.kwargs["box"], [2, 3, 50, 40]
    )
    segmenter.release_image()
    predictor.reset_image.assert_called_once()
    assert segmenter.candidate_count == 0 and segmenter.current_image is None
    with pytest.raises(ValueError):
        segmenter.candidate(0)


@pytest.mark.parametrize("shape", [(-1, 1, 2), (-1, 2)])
def test_freehand_uses_interior_points_on_both_opencv_layouts(
    monkeypatch, predictor, shape
):
    find = cv2.findNonZero
    monkeypatch.setattr(cv2, "findNonZero", lambda m: find(m).reshape(*shape))
    camera = agi_camera.AGICamera(use_gpu=False)
    camera.set_segmentation_backend("sam2")
    camera.set_image(np.zeros((48, 80, 3), np.uint8))
    mask = camera.select_object_with_path([(10, 4), (50, 4), (50, 44), (10, 44)])
    points = predictor.predict.call_args.kwargs["point_coords"]
    assert points.shape == (5, 2)
    assert np.all(points[:, 0] > 10) and np.all(points[:, 0] < 50)
    assert np.all(points[:, 1] > 4) and np.all(points[:, 1] < 44)
    assert mask[22, 32] and not mask[:, 51:].any()
    assert camera.segmenter.last_backend == "SAM 2"
    assert camera.segmenter.candidate_count == 0


def test_failed_gpu_prompt_reencodes_on_cpu(predictor):
    segmenter = agi_camera.ObjectSegmenter(backend="sam2")
    segmenter.device = "mps"
    segmenter.set_image(np.zeros((48, 80, 3), np.uint8))
    predictor.predict.side_effect = [
        RuntimeError("GPU"),
        predictor.predict.return_value,
    ]
    mask = segmenter.segment_at_point(25, 23)
    assert mask[23, 25] and segmenter.device == "cpu"
    predictor.model.to.assert_called_once_with("cpu")
    predictor.reset_image.assert_called_once()
    assert predictor.set_image.call_count == predictor.predict.call_count == 2


def test_sam2_missing_or_disabled_never_downloads(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="--only sam2"):
        Sam2Predictor(tmp_path)
    monkeypatch.setenv("AIP_NO_AI", "1")
    with pytest.raises(RuntimeError, match="已停用"):
        Sam2Predictor(tmp_path)
    assert not list(tmp_path.iterdir())


def test_hardware_pooling_keeps_interleaved_qkv_channels():
    torch = pytest.importorskip("torch")
    from src.ai.sam2_predictor import _mps_pooling

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    values = torch.arange(2 * 16 * 16 * 3 * 48, dtype=torch.float32).reshape(
        2, 16, 16, 3, 48
    )
    pool = torch.nn.functional.max_pool2d
    expected = pool(values[:, :, :, 0].permute(0, 3, 1, 2), 2, 2)
    interleaved = values.to(device)[:, :, :, 0].permute(0, 3, 1, 2)
    assert not interleaved.is_contiguous()
    with _mps_pooling():
        result = pool(interleaved, 2, 2)
    assert torch.equal(result.cpu(), expected)
    assert pool is torch.nn.functional.max_pool2d


def test_changing_candidates_is_non_destructive_and_failed_retry_keeps_mask(
    app, editor, predictor
):
    panel = editor.agi_panel
    editor.tabs.setCurrentIndex(1)
    editor.resize(910, 605)
    app.processEvents()
    panel.segment_backend.setCurrentIndex(panel.segment_backend.findData("sam2"))
    editor._on_object_box_selected(10, 4, 70, 44)
    until(app, lambda: editor.thread is None)
    camera = editor.model_manager.get_model("agi_camera")
    first = panel.selection
    assert first is camera.current_mask
    assert panel.candidate_btn.isVisible() and "1/2" in panel.candidate_btn.text()
    assert editor.tabs.currentWidget().horizontalScrollBar().maximum() == 0
    panel.candidate_btn.click()
    until(app, lambda: editor.thread is None)
    second = panel.selection
    assert second is camera.current_mask and not np.array_equal(first, second)
    predictor.predict.assert_called_once()
    assert "2/2" in panel.candidate_btn.text()
    predictor.predict.side_effect = ValueError("bad prompt")
    editor._on_object_selected(22, 19)
    until(app, lambda: editor.thread is None)
    assert panel.selection is second and camera.current_mask is second
    assert panel.cutout_btn.isEnabled() and not panel.candidate_btn.isVisible()
    assert not editor.isWindowModified()
    panel.segment_backend.setCurrentIndex(panel.segment_backend.findData("grabcut"))
    editor._on_object_path_selected([(0, 0), (40, 12), (40, 40)])
    until(app, lambda: editor.thread is None)
    assert camera.segmenter.predictor is None and panel.selection is not second
    assert camera.segmenter.last_backend == "traditional"


def test_optional_probe_requires_verified_files_and_explicit_selection(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(model_status, "MODELS_DIR", tmp_path)
    folder, _, files = model_spec(tmp_path, "sam2")
    folder.mkdir()
    import hashlib

    monkeypatch.setitem(
        model_status.OPTIONAL_FILES["sam2"],
        "files",
        {"config.json": (2, hashlib.sha256(b"{}").hexdigest())},
    )
    assert "model.safetensors" in files
    mock = Mock(return_value={"state": "passed", "detail": "ok"})
    monkeypatch.setattr(camera_probe, "probe", mock)
    assert models.main(["--probe", "sam2", "--json"]) == 1
    assert (
        json.loads(capsys.readouterr().out)["models"][0]["probe"]["state"] == "skipped"
    )
    mock.assert_not_called()
    (folder / "config.json").write_bytes(b"{}")
    assert models.main(["--probe", "sam2", "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)["models"]
    assert row["key"] == "sam2" and row["probe"]["state"] == "passed"
    mock.assert_called_once()
    assert mock.call_args.args[0] == "sam2"
