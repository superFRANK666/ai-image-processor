"""Portable, local-only grading recipes. No UI or model loading required."""

import hashlib
import json
import logging
import math
import unicodedata
from pathlib import Path

from ..ai.nlp_color_parser import ColorGradingParams
from ..ai.tone import validate_curve
from ..utils.publication import write_new

MAX_BYTES = 16384
SCHEMA = "ai-image-processor/grade/v1"
RANGES = {
    "exposure": (-2, 2),
    "contrast": (0.5, 2),
    "saturation": (0, 2),
    "hue_shift": (-180, 180),
    "vignette": (0, 100),
    "grain": (0, 100),
    "fade": (0, 1),
    **dict.fromkeys(
        (
            "highlights",
            "shadows",
            "whites",
            "blacks",
            "temperature",
            "tint",
            "vibrance",
            "split_tone_balance",
            "clarity",
            "dehaze",
        ),
        (-100, 100),
    ),
}


def validate_params(data):
    """Validate the exact clipboard / v1 file fields and own all mutable values."""
    if (
        not isinstance(data, dict)
        or data.keys() != ColorGradingParams().to_dict().keys()
    ):
        raise ValueError("调色参数缺失或包含未知字段")
    values = data.copy()
    for field, (low, high) in RANGES.items():
        value = data[field]
        if (
            type(value) not in (int, float)
            or not low <= value <= high
            or not math.isfinite(value)
        ):
            raise ValueError(f"{field} 超出范围 {low} 到 {high}")
    for field in ("split_tone_shadows", "split_tone_highlights"):
        color = data[field]
        if (
            not isinstance(color, list)
            or len(color) != 3
            or not all(type(v) is int and 0 <= v <= 255 for v in color)
        ):
            raise ValueError("分离色调需要三个 0 到 255 的整数")
        values[field] = list(color)
    if data["tone_curve"] is not None:
        values["tone_curve"] = validate_curve(data["tone_curve"])
    return ColorGradingParams(**values)


def _unique_object(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("配方包含重复字段")
    return values


def _decode(text):
    if len(text) > MAX_BYTES:
        raise ValueError("配方不能超过 16 KiB")
    try:
        return json.loads(text, object_pairs_hook=_unique_object)
    except (RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("配方 JSON 格式不正确") from exc


def parse_clipboard(text):
    return validate_params(_decode(text))


def _name(name):
    if (
        not isinstance(name, str)
        or not 1 <= len(name.strip()) <= 48
        or not name.strip().isprintable()
    ):
        raise ValueError("配方名需要 1 到 48 个可显示字符")
    return name.strip()


def encode_recipe(name, params):
    obj = {
        "schema": SCHEMA,
        "name": _name(name),
        "params": validate_params(params.to_dict()).to_dict(),
    }
    return (
        json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")


def read_recipe(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("配方不能超过 16 KiB")
    data = _decode(raw.decode("utf-8-sig"))
    if (
        not isinstance(data, dict)
        or data.keys() != {"schema", "name", "params"}
        or data["schema"] != SCHEMA
    ):
        raise ValueError("请选择 AI Image Processor v1 调色配方")
    return _name(data["name"]), validate_params(data["params"])


class RecipeStore:
    """One exclusive file per name. Names never become filesystem paths."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def _path(self, name):
        key = unicodedata.normalize("NFKC", _name(name)).casefold()
        return self.folder / (hashlib.sha256(key.encode("utf-8")).hexdigest() + ".json")

    def save(self, name, params):
        data = encode_recipe(name, params)
        self.folder.mkdir(parents=True, exist_ok=True)
        write_new(self._path(name), data)

    def delete(self, name):
        self._path(name).unlink()

    def load(self):
        recipes = {}
        for path in self.folder.glob("*.json"):
            try:
                name, params = read_recipe(path)
                if path != self._path(name):
                    raise ValueError("配方文件名不匹配")
                recipes[name] = params
            except (OSError, ValueError) as exc:
                logging.getLogger(__name__).warning(
                    "已跳过不可读取的配方 %s (%s)", path.name, exc
                )
        return dict(sorted(recipes.items(), key=lambda item: item[0].casefold()))
