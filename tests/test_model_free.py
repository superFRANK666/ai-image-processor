import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from src import models
from src.core import model_status
from src.ui.model_status_dialog import ModelStatusDialog


def test_cli_disables_model_loaders_before_import(tmp_path):
    env = dict(os.environ)
    env.pop("AIP_NO_AI", None)
    env.pop("AIP_MODELS_DIR", None)
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        AIP_HOME=str(tmp_path),
        PYTHONIOENCODING="utf-8",
    )
    # Check a fresh interpreter so imports from earlier tests cannot hide a load.
    program = """
import main, sys
from types import SimpleNamespace
def verify():
    from src.core.runtime import models_enabled, low_memory
    assert not models_enabled() and low_memory()
    from src.ai import DepthEstimator, NLPColorParser, ObjectSegmenter
    from src.core.camera_probe import scene
    from src.core.model_status import report
    from src.core.config import MODELS_DIR
    import cv2
    import numpy as np
    assert cv2.getNumThreads() in (0, 1)
    from src.ai.local_llm_analyzer import LocalLLMColorAnalyzer
    try:
        LocalLLMColorAnalyzer()
    except RuntimeError as exc:
        assert "已停用" in str(exc)
    else:
        raise AssertionError("unexpected LLM initialization")
    parser = NLPColorParser()
    assert not parser.use_llm and parser.text_encoder is None
    assert parser.parse('提高曝光，降低对比度').contrast == 0.8
    image = scene()
    segmenter = ObjectSegmenter()
    segmenter.set_image(image)
    mask = segmenter.segment_with_box(178, 115, 424, 366)
    assert segmenter.predictor is None and mask.shape == image.shape[:2]
    depth = DepthEstimator()
    assert depth.backend == "traditional" and depth.device == "cpu"
    assert np.isfinite(depth.estimate_depth(image)).all()
    status = report(probe_camera=True, probe_encoders=True)
    assert not status["models_enabled"] and status["torch_version"] is None
    assert all(r["probe"]["state"] == "skipped" for r in status["models"] if "probe" in r)
    assert not MODELS_DIR.exists()
    assert not {"torch", "transformers", "sentence_transformers", "src.mobile_sam",
                "onnxruntime", "trimesh", "open3d"} & sys.modules.keys()
sys.modules["src.ui"] = SimpleNamespace(main=verify)
main.main()
"""
    subprocess.run(
        [sys.executable, "-c", program, "--no-ai", "--low-memory"],
        env=env,
        cwd=tmp_path,
        check=True,
        timeout=60,
    )


def test_no_ai_diagnostics_are_read_only(app, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("AIP_NO_AI", "true")
    monkeypatch.setattr(model_status, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(
        model_status, "_pinned", lambda *_: {"state": "verified", "detail": "ok"}
    )
    assert models.main(["--probe-camera", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["models_enabled"]
    assert all(row["probe"]["state"] == "skipped" for row in result["models"])
    status = model_status.report()
    dialog = ModelStatusDialog(status)
    assert not dialog.test_btn.isEnabled() and not dialog.encoder_btn.isEnabled()
    assert dialog.copy_btn.isEnabled()
    dialog.deleteLater()
    assert not list(tmp_path.iterdir())


def test_no_ai_covers_onnx_and_explicit_llm(tmp_path, monkeypatch):
    from src.ai import ColorGradingEngine, DepthEstimator, agi_camera
    from src.ai.local_llm_analyzer import LocalLLMColorAnalyzer

    monkeypatch.setenv("AIP_NO_AI", "yes")
    onnx = tmp_path / "custom.onnx"
    onnx.touch()
    runtime = Mock()
    monkeypatch.setattr(agi_camera, "ort", runtime)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    assert DepthEstimator(onnx).session is None
    assert ColorGradingEngine(onnx).session is None
    runtime.InferenceSession.assert_not_called()
    with pytest.raises(RuntimeError, match="已停用"):
        LocalLLMColorAnalyzer()


def test_no_ai_uses_metadata_and_traditional_features(monkeypatch, tmp_path):
    from src.ai import ImageIndexDatabase, image_retrieval

    monkeypatch.setenv("AIP_NO_AI", "1")
    loader = Mock(side_effect=AssertionError("unexpected model request"))
    monkeypatch.setattr(image_retrieval, "load_encoder", loader)
    db = ImageIndexDatabase(tmp_path, memory_only=True)
    image = np.full((20, 40, 3), (0, 0, 255), np.uint8)
    key = db.add_image("测试.png", image)
    assert db.search_by_text("[横图] #ff0000")[0]["id"] == key
    assert db.search_by_text("测试")[0]["match_type"] == "name"
    assert db.search_by_text("一朵花") == []
    assert db.search_similar(image)[0]["id"] == key
    with pytest.raises(RuntimeError, match="已停用"):
        db.rebuild_all_indexes()
    loader.assert_not_called()
