"""Offline inference smoke test on an isolated, deterministic synthetic scene."""

from time import perf_counter

import cv2
import numpy as np


def scene():
    image = np.full((480, 640, 3), (180, 150, 100), np.uint8)
    image[250:] = (92, 120, 86)
    cv2.ellipse(image, (325, 362), (140, 20), 0, 0, 360, (53, 70, 43), -1)
    cv2.circle(image, (300, 240), 116, (39, 69, 226), -1)
    cv2.circle(image, (256, 196), 23, (130, 145, 252), -1)
    return image


def _segment(image, use_gpu):
    from ..ai.agi_camera import ObjectSegmenter

    model = ObjectSegmenter(use_gpu=use_gpu)
    if model.predictor is None:
        raise RuntimeError("无法加载 MobileSAM，请检查 Torch、torchvision 和 timm")
    model.set_image(image)
    mask = model.segment_with_box(178, 115, 424, 366)
    if model.last_backend != "MobileSAM":
        raise RuntimeError("MobileSAM 推理未完成，检测到传统分割回退")
    if mask is None or mask.shape != image.shape[:2] or not 0 < mask.mean() < 255:
        raise RuntimeError("MobileSAM 返回了无效选区")
    expected = np.zeros_like(mask)
    cv2.circle(expected, (300, 240), 116, 255, -1)
    iou = np.count_nonzero(mask & expected) / np.count_nonzero(mask | expected)
    if iou < 0.5:
        raise RuntimeError(f"MobileSAM 未正确定位测试主体，交并比 {iou:.4f}")
    return model.device, {"circle_iou": round(iou, 4)}


def _depth(image, use_gpu):
    from ..ai.agi_camera import DepthEstimator

    model = DepthEstimator(use_gpu=use_gpu)
    if model.backend != "depth-anything":
        raise RuntimeError("无法加载 Depth Anything，请检查 Torch 和 Transformers")
    depth = model.estimate_depth(image)
    if (
        depth.shape != image.shape[:2]
        or not np.isfinite(depth).all()
        or np.ptp(depth) < 0.1
    ):
        raise RuntimeError("深度图尺寸、数值或动态范围异常")
    return model.device, {"depth_range": round(float(np.ptp(depth)), 4)}


def probe(key, expected):
    run = {"mobile-sam": _segment, "depth-anything-small": _depth}[key]
    start = perf_counter()
    try:
        # A fresh model per test protects the user's active image and SAM cache.
        actual, metrics = run(scene(), expected != "cpu")
    except Exception as exc:  # noqa: BLE001 - report a broken optional backend separately
        return {"state": "failed", "detail": str(exc) or type(exc).__name__}
    duration = round((perf_counter() - start) * 1000)
    ok = actual == expected
    label = "通过" if ok else f"未使用首选设备 {expected.upper()}"
    return {
        "state": "passed" if ok else "fallback",
        "device": actual,
        "elapsed_ms": duration,
        "detail": f"{label} · {actual.upper()} · {duration} ms",
        **metrics,
    }
