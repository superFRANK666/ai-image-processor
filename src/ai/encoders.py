"""Local SentenceTransformer loading, device fallback and checked embeddings."""

import logging
from pathlib import Path

import numpy as np

from ..core.runtime import models_enabled, torch_device

logger = logging.getLogger(__name__)


def load_encoder(path, use_gpu=True, **kwargs):
    if not models_enabled():
        raise RuntimeError("本次启动已停用 AI 模型")
    import torch
    from sentence_transformers import SentenceTransformer

    device = torch_device(torch, use_gpu)
    options = kwargs.copy()
    # With Torch 2.8 on MPS, DistilBERT's SDPA path returned incorrect but
    # finite embeddings for unpadded queries. Keep the model on the GPU and
    # use explicit attention for this encoder only.
    eager = device == "mps" and Path(path).name == "clip-ViT-B-32-multilingual-v1"
    if eager:
        options["model_kwargs"] = {
            **(kwargs.get("model_kwargs") or {}),
            "attn_implementation": "eager",
        }
    try:
        return SentenceTransformer(path, device=device, **options)
    except (RuntimeError, TypeError, ValueError) as exc:
        if device == "cpu" or (not eager and not isinstance(exc, RuntimeError)):
            raise
        logger.warning("编码器未能加载到 %s，使用 CPU 重试", device)
    return SentenceTransformer(path, device="cpu", **kwargs)


def _encode(model, inputs, expected_shape, **kwargs):
    values = np.asarray(model.encode(inputs, **kwargs), dtype=np.float64)
    if values.ndim != len(expected_shape) or any(
        n is not None and n != actual for n, actual in zip(expected_shape, values.shape)
    ):
        raise ValueError("特征向量尺寸异常")
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("特征向量无效")
    return (values / lengths).astype(np.float32)


def unit_vectors(model, inputs, expected_shape, **kwargs):
    """Retry a failed accelerated encode once, keeping the model on CPU."""
    try:
        return _encode(model, inputs, expected_shape, **kwargs)
    except (RuntimeError, ValueError):
        device = str(getattr(model, "device", "cpu")).split(":")[0]
        if device not in ("cuda", "mps"):
            raise
        logger.warning("%s 编码失败，使用 CPU 重试", device)
    model.to("cpu")
    return _encode(model, inputs, expected_shape, **kwargs)
