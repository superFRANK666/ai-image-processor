"""Match stored photo metadata without opening image files or loading models."""

import json
import operator
import re
from dataclasses import dataclass, replace
from functools import cached_property

import cv2
import numpy as np

SHAPES = ("横图", "竖图", "方图")
TONES = ("明亮", "暗调", "低饱和")
TOKEN = re.compile(
    r"(?<!\S)(#[0-9a-fA-F]{6}|\[(?:横图|竖图|方图|明亮|暗调|低饱和)\])(?!\S)"
)


def matches_criteria(metadata, where):
    """Mirror the basic Chroma metadata comparisons for in-memory image search."""
    operations = {
        "$eq": operator.eq,
        "$ne": operator.ne,
        "$gt": operator.gt,
        "$gte": operator.ge,
        "$lt": operator.lt,
        "$lte": operator.le,
        "$in": lambda actual, choices: actual in choices,
        "$nin": lambda actual, choices: actual not in choices,
    }
    for name, condition in where.items():
        if name in ("$and", "$or"):
            combine = all if name == "$and" else any
            if not combine(matches_criteria(metadata, item) for item in condition):
                return False
            continue
        if not isinstance(condition, dict):
            condition = {"$eq": condition}
        try:
            for op, value in condition.items():
                if op not in operations or not operations[op](
                    metadata.get(name), value
                ):
                    return False
        except TypeError:
            return False
    return True


def _lab(bgr):
    colors = np.asarray(bgr, dtype=np.float32).reshape(1, -1, 3)
    if not np.isfinite(colors).all() or colors.min() < 0 or colors.max() > 255:
        raise ValueError("主色超出范围")
    return cv2.cvtColor(colors / 255, cv2.COLOR_BGR2LAB)[0]


@dataclass(frozen=True)
class LibraryQuery:
    text: str = ""
    shape: str = ""
    tone: str = ""
    color: str = ""

    @classmethod
    def parse(cls, raw):
        options = {}
        for token in TOKEN.findall(raw):
            if token.startswith("#"):
                options["color"] = token.upper()
            else:
                name = token[1:-1]
                options["shape" if name in SHAPES else "tone"] = name
        return cls(TOKEN.sub("", raw).strip(), **options)

    def with_option(self, key, value):
        query = replace(self, **{key: value})
        labels = [f"[{word}]" for word in (query.shape, query.tone) if word]
        return " ".join(filter(None, [query.text, *labels, query.color]))

    @property
    def filtered(self):
        return bool(self.shape or self.tone or self.color)

    @cached_property
    def target(self):
        return _lab(list(reversed(bytes.fromhex(self.color[1:]))))[0]

    def match(self, metadata):
        """Return None for excluded photos. Higher scores indicate closer colours."""
        try:
            if self.shape:
                w, h = metadata["width"], metadata["height"]
                if min(w, h) <= 0:
                    return None
                shape = "横图" if w > h else "竖图" if h > w else "方图"
                if shape != self.shape:
                    return None
            if self.tone == "明亮" and not metadata["brightness"] >= 170:
                return None
            if self.tone == "暗调" and not metadata["brightness"] <= 85:
                return None
            if self.tone == "低饱和" and not metadata["saturation"] <= 25:
                return None
            if not self.color:
                return 1.0
            palette = metadata["dominant_colors"]
            if isinstance(palette, str):
                palette = json.loads(palette)
            # The first three BGR centres are ordered by area in the index.
            colors = _lab(palette[:3])
            distance = float(np.linalg.norm(colors - self.target, axis=1).min())
            return 1 - distance / 100 if distance <= 35 else None
        except (ValueError, KeyError, TypeError, OverflowError, cv2.error):
            # One incomplete/older metadata record must not abort the search.
            return None
