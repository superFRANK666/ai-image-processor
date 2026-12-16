"""Serial, cancellable, non-destructive photo export for the GUI and CLI."""

from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2

from ..ai import ColorGradingEngine, ColorGradingParams
from ..ai.tone import auto_curve, histograms
from ..utils.pixels import output_pixels, read_pixels
from ..utils.publication import write_new
from .config import SUPPORTED_FORMATS
from .recipes import validate_params

FORMATS = {"jpg": "JPEG", "png": "PNG", "webp": "WebP"}


@dataclass(frozen=True)
class ExportOptions:
    output: Path
    format: str = "jpg"
    quality: int = 92
    max_edge: int = 0
    suffix: str = "_edited"
    skip_existing: bool = False
    params: ColorGradingParams | None = None
    automatic: bool = False

    def __post_init__(self):
        if not str(self.output).strip():
            raise ValueError("请指定输出目录")
        object.__setattr__(self, "output", Path(self.output).expanduser().absolute())
        if self.format not in FORMATS:
            raise ValueError("请选择 JPEG、PNG 或 WebP")
        if type(self.quality) is not int or not 1 <= self.quality <= 100:
            raise ValueError("质量范围为 1 到 100")
        if type(self.max_edge) is not int or not 0 <= self.max_edge <= 65535:
            raise ValueError("最长边范围为 1 到 65535，0 表示原尺寸")
        if (
            len(self.suffix) > 32
            or not self.suffix.isprintable()
            or any(c in self.suffix for c in '/\\:*?"<>|')
        ):
            raise ValueError("文件名后缀不能含路径分隔符或特殊字符，最多 32 个字符")
        if self.params is not None:
            if self.automatic:
                raise ValueError("自动曲线与固定配方只能选一种")
            # Snapshot nested lists as well as scalar values for the worker.
            object.__setattr__(self, "params", validate_params(self.params.to_dict()))

    def filename(self, path):
        return f"{Path(path).stem}{self.suffix}.{self.format}"


@dataclass(frozen=True)
class ExportResult:
    source: Path
    status: str
    target: Path | None = None
    message: str = ""
    size: tuple[int, int] | None = None
    bytes_written: int = 0


def gather_sources(entries, *, cancelled=lambda: False):
    """Expand folders one level, keeping input order and removing exact repeats."""
    images = {}
    for entry in entries:
        if cancelled():
            return []
        path = Path(entry).expanduser().absolute()
        if path.is_dir():
            children = []
            for child in path.iterdir():
                if cancelled():
                    return []
                if child.suffix.lower() in SUPPORTED_FORMATS and child.is_file():
                    children.append(child)
            children.sort(key=lambda p: (p.name.casefold(), p.name))
            images.update(dict.fromkeys(children))
        else:
            # Keep explicit bad inputs as individual failures so other photos
            # from a mixed drop or CLI invocation can still be exported.
            images[path] = None
    return list(images)


def _key(name):
    # Avoid ambiguous output names even if subsequently copied to another OS.
    return unicodedata.normalize("NFC", name).casefold()


class _Names:
    def __init__(self, options, sources):
        self.options = options
        self.taken = {_key(p.name) for p in sources if p.parent == options.output}
        self.next_index = {}

    def allocate(self, source):
        base = self.options.output / self.options.filename(source)
        key = _key(base.name)
        index = self.next_index.get(key, 1)
        while True:
            path = (
                base
                if index == 1
                else base.with_name(f"{base.stem}_{index}{base.suffix}")
            )
            name = _key(path.name)
            if name not in self.taken and not os.path.lexists(path):
                self.taken.add(name)
                if not self.options.skip_existing:
                    self.next_index[key] = index + 1
                return path
            if self.options.skip_existing:
                return None
            index += 1


def _render(path, options, engine, cancelled, preview_limit=0):
    limit = options.max_edge
    if preview_limit:
        limit = min(limit or preview_limit, preview_limit)
    bgr, alpha = read_pixels(path, limit)
    if cancelled():
        raise InterruptedError()
    params = options.params
    if options.automatic:
        curve = auto_curve(histograms(bgr, alpha)[0])
        if curve is not None:
            params = ColorGradingParams(tone_curve=curve)
    if params is not None:
        bgr = engine.apply_grading(bgr, params, cancelled=cancelled)
    return output_pixels(bgr, alpha, options.format)


def _encode(pixels, options):
    flags = {
        "jpg": [cv2.IMWRITE_JPEG_QUALITY, options.quality],
        "webp": [cv2.IMWRITE_WEBP_QUALITY, options.quality],
        "png": [cv2.IMWRITE_PNG_COMPRESSION, 3],
    }
    ok, data = cv2.imencode("." + options.format, pixels, flags[options.format])
    if not ok or not data.size:
        raise ValueError(f"无法编码 {FORMATS[options.format]}，请检查尺寸和编码器")
    return data


def preview(path, options, limit=640):
    """Small proof of the selected format, quality and grade, with no disk writes."""
    frame = _render(
        path, options, ColorGradingEngine(), lambda: False, preview_limit=limit
    )
    return cv2.imdecode(_encode(frame, options), cv2.IMREAD_UNCHANGED)


def _export_one(path, target, options, names, engine, cancelled):
    pixels = _render(path, options, engine, cancelled)
    if cancelled():
        raise InterruptedError()
    size = pixels.shape[1], pixels.shape[0]
    data = _encode(pixels, options)
    del pixels
    while target is not None:
        if cancelled():
            raise InterruptedError()
        try:
            write_new(target, data)
            return ExportResult(
                path, "saved", target, size=size, bytes_written=data.nbytes
            )
        except FileExistsError:
            # A competing exporter may have claimed this name during encoding.
            target = names.allocate(path)
    return ExportResult(path, "skipped", message="同名文件已存在")


def export_images(
    sources, options, *, cancelled=lambda: False, started=None, dry_run=False
):
    """Yield one small record per completed item. Never retain previous image buffers."""
    paths = list(dict.fromkeys(Path(p).absolute() for p in sources))
    if not paths or cancelled():
        return
    if options.output.exists() and not options.output.is_dir():
        raise NotADirectoryError(f"输出位置不是文件夹：{options.output}")
    if not dry_run:
        options.output.mkdir(parents=True, exist_ok=True)
    names = _Names(options, paths)
    engine = ColorGradingEngine()
    for path in paths:
        if cancelled():
            break
        if started:
            started(path)
        if cancelled():
            break
        try:
            if not path.is_file():
                raise FileNotFoundError("找不到源文件")
            if path.suffix.lower() not in SUPPORTED_FORMATS:
                raise ValueError("不支持此文件格式")
            target = names.allocate(path)
            if target is None:
                result = ExportResult(path, "skipped", message="同名文件已存在")
            elif dry_run:
                result = ExportResult(path, "planned", target)
            else:
                result = _export_one(path, target, options, names, engine, cancelled)
        except Exception as exc:  # noqa: BLE001 - isolate each third-party decoder failure
            if isinstance(exc, InterruptedError) and cancelled():
                break
            result = ExportResult(
                path, "failed", message=str(exc) or type(exc).__name__
            )
        yield result
