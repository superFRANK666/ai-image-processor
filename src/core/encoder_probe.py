"""Offline checks with two synthetic colours and fixed sample prompts."""

import numpy as np

from ..ai.encoders import load_encoder, unit_vectors
from .camera_probe import scene
from .model_status import measured


def _run(key, path, expected, visuals):
    encoder = load_encoder(path, use_gpu=expected != "cpu", local_files_only=True)
    if key == "minilm":
        pairs = ["太阳落山", "冬天", "日落", "雪景"]
        vectors = unit_vectors(encoder, pairs, (4, 384))
        text, targets = vectors[:2], vectors[2:]
    else:
        if key == "clip":
            from PIL import Image

            image = scene()
            scenes = [Image.fromarray(image[:, :, ::-1]), Image.fromarray(image)]
            targets = unit_vectors(encoder, scenes, (2, 512))
            prompts = ["a red ball", "a blue ball"]
        else:
            targets = visuals["clip"]
            prompts = ["红色的球", "蓝色的球"]
        text = unit_vectors(encoder, prompts, (2, 512))
    similarities = np.einsum("ij,kj->ik", text, targets)
    margins = np.diag(similarities) - np.diag(similarities[:, ::-1])
    if (margins <= 0).any():
        raise RuntimeError("测试样本排序异常，请检查编码器是否配套")
    if key == "clip":
        # Keep two small embeddings for the next test, never the whole model.
        visuals["clip"] = targets
    actual = str(encoder.device).split(":")[0]
    return actual, {
        "dimensions": text.shape[1],
        "correct": 2,
        "min_margin": round(float(margins.min()), 5),
    }


def probe_encoder(key, path, expected, visuals):
    if key == "multilingual" and "clip" not in visuals:
        return {"state": "skipped", "detail": "需要先通过 CLIP 图像特征检查"}
    return measured(expected, lambda: _run(key, path, expected, visuals))
