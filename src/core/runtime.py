"""Resource policies shared by the AI backends. Importing this module does not load Torch."""

import os

import cv2


def low_memory():
    return os.environ.get("AIP_LOW_MEMORY", "").lower() in ("1", "true", "yes")


def torch_device(torch, use_gpu=True):
    if not use_gpu or torch is None or os.environ.get("AIP_DEVICE") == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps is not None and mps.is_available() else "cpu"


def limited_image(image, limit):
    """Bound feature and geometry intermediates without modifying the editor's original."""
    h, w = image.shape[:2]
    if max(h, w) <= limit:
        return image
    scale = limit / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
