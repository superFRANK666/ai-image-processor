"""Non-destructive subject masking and PNG output, independent of the segmenter."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from ..core.runtime import low_memory
from ..utils.pixels import blend_pixels, open_still, oriented_8bit
from ..utils.publication import write_new
from .local_grading import LocalGrade, render_local


@dataclass(frozen=True)
class Stroke:
    """Brush coordinates and radius are always in original image pixels."""

    points: tuple[tuple[int, int], ...]
    radius: int
    add: bool


@dataclass(frozen=True)
class CutoutOptions:
    mode: str = "transparent"
    color: tuple[int, int, int] = (255, 255, 255)  # RGB
    photo: str | None = None
    anchor: tuple[float, float] = (0.5, 0.5)
    invert: bool = False
    offset: int = 0
    feather: int = 2
    clean_edges: bool = True
    blur: int = 24
    crop: bool = False
    padding: int = 12
    local: LocalGrade | None = None

    def __post_init__(self):
        if self.mode not in ("transparent", "solid", "blur", "mask", "photo", "local"):
            raise ValueError("未知的抠图输出模式")
        if self.mode == "local" and not isinstance(self.local, LocalGrade):
            raise ValueError("缺少局部调色设置")
        if len(self.anchor) != 2 or not all(0 <= v <= 1 for v in self.anchor):
            raise ValueError("背景位置无效")
        if len(self.color) != 3 or not all(
            type(c) is int and 0 <= c <= 255 for c in self.color
        ):
            raise ValueError("背景颜色无效")
        for v, low, high in (
            (self.offset, -32, 32),
            (self.feather, 0, 64),
            (self.blur, 1, 160),
            (self.padding, 0, 4096),
        ):
            if type(v) is not int or not low <= v <= high:
                raise ValueError("边缘、虚化或留白设置超出范围")

    def scaled(self, scale):
        return replace(
            self,
            offset=round(self.offset * scale),
            feather=round(self.feather * scale),
            blur=max(1, round(self.blur * scale)),
            padding=round(self.padding * scale),
        )


def _soften(array, radius):
    """Two box filters approximate a soft kernel with exactly radius pixels of support."""
    for r in (radius // 2, radius - radius // 2):
        if r:
            array = cv2.blur(
                array, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE
            )
    return array


def refine_mask(mask, options, strokes=(), scale=1.0):
    """Replay local brush edits on an 8-bit selection before edge processing."""
    if mask.ndim != 2 or mask.dtype != np.uint8 or not mask.size:
        raise ValueError("需要非空的 8 位单通道选区")
    alpha = cv2.bitwise_not(mask) if options.invert else mask
    if strokes and alpha is mask:
        alpha = mask.copy()
    for stroke in strokes:
        if not stroke.points or not 1 <= stroke.radius <= 4096:
            raise ValueError("无效的画笔笔迹")
        points = np.asarray(stroke.points, dtype=np.float64)
        points = np.rint((points + 0.5) * scale - 0.5).astype(np.int32)
        value = 255 if stroke.add else 0
        radius = max(1, round(stroke.radius * scale))
        if len(points) == 1:
            cv2.circle(alpha, tuple(points[0]), radius, value, -1)
        else:
            cv2.polylines(alpha, [points], False, value, thickness=2 * radius)
    if options.offset:
        size = 2 * abs(options.offset) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        transform = cv2.dilate if options.offset > 0 else cv2.erode
        alpha = transform(alpha, kernel)
    return _soften(alpha, options.feather)


def bounds(alpha, options):
    """Return an exclusive crop rectangle including the entire feathered edge."""
    h, w = alpha.shape
    x, y, width, height = cv2.boundingRect(alpha)
    if not width or not height:
        raise ValueError("选区为空，请补选主体或减小收缩量")
    if not options.crop:
        return 0, 0, w, h
    p = options.padding
    return max(0, x - p), max(0, y - p), min(w, x + width + p), min(h, y + height + p)


def _nearby_colors(image, alpha, radius, rect, *, foreground=False):
    """Estimate colour using only opaque subject pixels or only background pixels."""
    x, y, right, bottom = rect
    x0, y0 = max(0, x - radius), max(0, y - radius)
    region = image[y0 : bottom + radius, x0 : right + radius]
    matte = alpha[y0 : bottom + radius, x0 : right + radius]
    visible = matte >= 250 if foreground else matte < 128
    # Softening the weight alongside the colour avoids a dark halo at the boundary.
    weighted = np.zeros((*visible.shape, 4), np.float32)
    weighted[..., :3] = region * visible[..., None]
    weighted[..., 3] = visible
    blurred = _soften(weighted, radius)[y - y0 : bottom - y0, x - x0 : right - x0]
    weight = blurred[..., 3:4]
    rgb = blurred[..., :3]
    np.divide(rgb, weight, out=rgb, where=weight > 0)
    # A wide feather can reach pixels where the entire filter window is
    # foreground. Fall back to their source colour, avoiding a black fringe.
    np.copyto(rgb, image[y:bottom, x:right], where=weight <= 0)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def load_backdrop(options, shape, rect=None):
    """Cover the original canvas without distortion. Decode only the output crop when feasible."""
    from PIL import Image

    if not options.photo:
        raise ValueError("请先选择背景照片")
    h, w = shape
    x, y, right, bottom = rect or (0, 0, w, h)
    with open_still(options.photo) as source:
        orientation = source.getexif().get(274)
        if source.format == "JPEG":
            source.draft("RGB", (h, w) if orientation in (5, 6, 7, 8) else (w, h))
        image = oriented_8bit(source, orientation)
        transparent = "A" in image.getbands() or "transparency" in image.info
        mode = "RGBA" if transparent else "RGB"
        if image.mode != mode:
            image = image.convert(mode)
        sw, sh = image.size
        ratio = min(sw / w, sh / h)
        x0 = max(0, sw - w * ratio) * options.anchor[0]
        y0 = max(0, sh - h * ratio) * options.anchor[1]
        box = (
            x0 + x * ratio,
            y0 + y * ratio,
            min(sw, x0 + right * ratio),
            min(sh, y0 + bottom * ratio),
        )
        fitted = image.resize(
            (right - x, bottom - y), Image.Resampling.LANCZOS, box=box
        )
        if transparent:
            white = Image.new("RGB", fitted.size, "white")
            white.paste(fitted, mask=fitted.getchannel("A"))
            fitted = white
        return cv2.cvtColor(np.asarray(fitted), cv2.COLOR_RGB2BGR)


def composite(
    image, alpha, options, *, backdrop=None, source_alpha=None, cancelled=lambda: False
):
    """Render from BGR + straight alpha, without changing the editor's buffers."""
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or alpha.shape != image.shape[:2]
        or alpha.dtype != np.uint8
    ):
        raise ValueError("照片和选区的尺寸或格式不匹配")
    left, top, right, bottom = bounds(alpha, options)
    if cancelled():
        raise InterruptedError()
    if options.mode == "local":
        return render_local(
            image,
            alpha,
            options.local,
            (left, top, right, bottom),
            source_alpha=source_alpha,
            cancelled=cancelled,
        )
    if options.mode == "mask":
        return alpha[top:bottom, left:right].copy()
    transparent = options.mode == "transparent"
    if options.mode == "photo":
        if backdrop is None:
            output = load_backdrop(options, alpha.shape, (left, top, right, bottom))
        else:
            output = backdrop[top:bottom, left:right].copy()
    else:
        output = np.empty(
            (bottom - top, right - left, 4 if transparent else 3), np.uint8
        )
    tile = 512 if low_memory() else 1024
    for y in range(top, bottom, tile):
        for x in range(left, right, tile):
            if cancelled():
                raise InterruptedError()
            x2, y2 = min(x + tile, right), min(y + tile, bottom)
            dst = output[y - top : y2 - top, x - left : x2 - left]
            src = image[y:y2, x:x2]
            a = alpha[y:y2, x:x2]
            rect = x, y, x2, y2
            if (
                options.clean_edges
                and options.feather
                and options.mode != "blur"
                and cv2.countNonZero(cv2.inRange(a, 1, 254))
            ):
                # Feathering exposes pixels from the old background. Extend
                # the subject colour outward, keeping fully opaque pixels intact.
                interior = _nearby_colors(
                    image, alpha, 2 * options.feather + 1, rect, foreground=True
                )
                strength = cv2.add(255 - a, 255 - a)
                src = blend_pixels(interior, src, strength)
            if transparent:
                # Do not leak the original background in fully transparent pixels.
                dst.fill(0)
                if cv2.countNonZero(a):
                    bgra = cv2.cvtColor(src, cv2.COLOR_BGR2BGRA)
                    bgra[..., 3] = a
                    cv2.copyTo(bgra, a, dst)
            elif np.all(a == 255):
                dst[:] = src
            else:
                if options.mode == "solid":
                    background = np.array(options.color[::-1], np.uint8)
                elif options.mode == "photo":
                    background = dst
                else:
                    background = _nearby_colors(image, alpha, options.blur, rect)
                dst[:] = blend_pixels(src, background, a)
    return output


def save_cutout(
    path,
    image,
    mask,
    options,
    strokes=(),
    *,
    source_alpha=None,
    cancelled=lambda: False,
):
    """Render at source resolution and exclusively publish a new PNG."""
    target = Path(path)
    if target.suffix.lower() != ".png":
        target = Path(str(target) + ".png")
    if cancelled():
        raise InterruptedError()
    alpha = refine_mask(mask, options, strokes)
    output = composite(
        image, alpha, options, source_alpha=source_alpha, cancelled=cancelled
    )
    del alpha
    if cancelled():
        raise InterruptedError()
    h, w = output.shape[:2]
    ok, data = cv2.imencode(".png", output, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    del output
    if not ok or not data.size:
        raise ValueError("无法编码 PNG")
    index = 1
    while True:
        if cancelled():
            raise InterruptedError()
        candidate = (
            target if index == 1 else target.with_name(f"{target.stem}_{index}.png")
        )
        if os.path.lexists(candidate):
            index += 1
            continue
        try:
            write_new(candidate, data)
            return candidate, w, h
        except FileExistsError:
            index += 1
