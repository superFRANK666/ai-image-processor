"""Blend subject and background recipes using a soft, full-resolution selection."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..core.recipes import validate_params
from ..utils.pixels import blend_pixels
from .color_grading_engine import ColorGradingEngine
from .nlp_color_parser import ColorGradingParams


@dataclass(frozen=True)
class LocalGrade:
    subject: ColorGradingParams | None = None
    background: ColorGradingParams | None = None
    subject_amount: int = 100
    background_amount: int = 100

    def __post_init__(self):
        for key in ("subject", "background"):
            params = getattr(self, key)
            if params is not None:
                if not isinstance(params, ColorGradingParams):
                    raise ValueError("请选择有效的调色配方")
                object.__setattr__(self, key, validate_params(params.to_dict()))
        for strength in (self.subject_amount, self.background_amount):
            if type(strength) is not int or not 0 <= strength <= 100:
                raise ValueError("调色强度应为 0 到 100 的整数")


def _strength(original, adjusted, percent):
    if not percent:
        return original
    if percent == 100:
        return adjusted
    return cv2.addWeighted(adjusted, percent / 100, original, 1 - percent / 100, 0)


def render_local(image, mask, grade, rect, *, source_alpha, cancelled):
    """Composite two synchronized strip streams into a single cropped output."""
    if source_alpha is not None and (
        source_alpha.shape != mask.shape or source_alpha.dtype != np.uint8
    ):
        raise ValueError("原图透明通道与选区不匹配")
    left, top, right, bottom = rect
    channels = 4 if source_alpha is not None else 3
    output = np.empty((bottom - top, right - left, channels), np.uint8)
    engine = ColorGradingEngine()
    subject = grade.subject if grade.subject_amount else None
    background = grade.background if grade.background_amount else None
    inside = engine.grading_strips(image, subject, cancelled=cancelled)
    outside = (
        None
        if subject == background
        else engine.grading_strips(image, background, cancelled=cancelled)
    )
    for y, fg in inside:
        bg = fg if outside is None else next(outside)[1]
        end = min(y + len(fg), bottom)
        if end <= top:
            continue
        start = max(y, top)
        tile = np.s_[start - y : end - y, left:right]
        source = np.s_[start:end, left:right]
        raw = image[source]
        a = _strength(raw, fg[tile], grade.subject_amount) if subject else raw
        b = _strength(raw, bg[tile], grade.background_amount) if background else raw
        result = blend_pixels(a, b, mask[source])
        target = output[start - top : end - top]
        if source_alpha is None:
            target[:] = result
        else:
            # Selection weights control colour only. Keep the photo's own
            # transparency and clear hidden RGB in fully transparent areas.
            alpha = source_alpha[source]
            target[..., :3] = result
            target[..., 3] = alpha
            target[alpha == 0] = 0
        if end == bottom:
            break
    return output
