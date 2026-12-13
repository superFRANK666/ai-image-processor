"""Run against installed native libraries without network downloads."""

import numpy as np
import pytest


def test_onnx_runtime(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from src.ai.agi_camera import DepthEstimator

    helper = onnx.helper
    # A tiny deterministic NCHW graph exercises the real runtime and normalization.
    source = helper.make_tensor_value_info(
        "image", onnx.TensorProto.FLOAT, [1, 3, 24, 40]
    )
    target = helper.make_tensor_value_info("depth", onnx.TensorProto.FLOAT, [1, 24, 40])
    node = helper.make_node("ReduceMean", ["image"], ["depth"], axes=[1], keepdims=0)
    graph = helper.make_graph([node], "depth_adapter", [source], [target])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    path = tmp_path / "test.onnx"
    onnx.save(model, str(path))
    estimator = DepthEstimator(path, use_gpu=False)
    assert estimator.backend == "onnx"
    image = np.zeros((36, 48, 3), np.uint8)
    image[:, 24:] = 255
    depth = estimator.estimate_depth(image)
    assert depth.shape == image.shape[:2]
    assert depth[15, 35] > depth[15, 5] + 0.5


def test_persistent_index(tmp_path, monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    pytest.importorskip("chromadb")
    from src.ai import image_retrieval as module

    monkeypatch.setattr(module, "load_encoder", None)
    index = module.ImageIndexDatabase(tmp_path)
    assert index.collection is not None
    index.add_group("样本")
    sample = np.full((24, 24, 3), 155, np.uint8)
    key = index.add_image("单图.png", sample, group="样本")
    index.update_image_metadata(key, {"name": "修改过的名称"})
    index.add_image("单图.png", sample, group="样本")
    reopened = module.ImageIndexDatabase(tmp_path)
    assert reopened.get_image_count() == 1
    assert reopened.get_images_by_group("样本")[0]["metadata"]["name"] == "修改过的名称"
    assert [row["id"] for row in reopened.search_similar(sample)] == [key]
