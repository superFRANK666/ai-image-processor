"""Shared 8-bit photo decoding, alpha handling and mask import."""

from contextlib import contextmanager

import cv2
import numpy as np


def _split_bgra(decoded):
    if decoded.dtype == np.uint16:
        decoded = (decoded >> 8).astype(np.uint8)
    return cv2.cvtColor(decoded, cv2.COLOR_BGRA2BGR), decoded[..., 3].copy()


def _opencv_pixels(path):
    """Keep the minimal desktop install usable without optional Pillow."""
    data = np.fromfile(path, dtype=np.uint8)
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("图片损坏或无法识别")
    if raw.ndim == 3 and raw.shape[2] == 4:
        return _split_bgra(raw)
    del raw
    return cv2.imdecode(data, cv2.IMREAD_COLOR), None


@contextmanager
def open_still(path):
    """Open one frame. An explicit stream avoids TIFF orientation errors with mmap."""
    from PIL import Image, UnidentifiedImageError

    with open(path, "rb") as stream:
        try:
            source = Image.open(stream)
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            # Respect Pillow's limit, including installations that promote
            # warnings to errors. Never disable it for concurrent readers.
            raise ValueError("图片像素数超过当前解码限制，请先核实来源并缩小原图") from exc
        except UnidentifiedImageError as exc:
            raise ValueError("图片损坏或无法识别") from exc
        with source:
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("多帧图片或多页文档请先拆分")
            yield source


def oriented_8bit(source, orientation):
    """Normalize image orientation before computing any crop or mask coordinates."""
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(source) if orientation in range(2, 9) else source
    if image.mode.startswith("I;16"):
        image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
    return image


def read_pixels(path, limit=0):
    """Apply EXIF orientation before grading. Decode JPEG at a reduced scale when possible."""
    try:
        from PIL import Image
    except ImportError:
        if limit:
            raise RuntimeError("批量缩放需要安装 Pillow") from None
        return _opencv_pixels(path)

    with open_still(path) as original:
        w, h = original.size
        scale = min(1, limit / max(w, h)) if limit else 1
        target = max(1, round(w * scale)), max(1, round(h * scale))
        transparent = "A" in original.getbands() or "transparency" in original.info
        if (
            scale == 1
            and transparent
            and original.mode in ("RGBA", "LA")
            and original.format in ("PNG", "WEBP")
            # PNG getexif() can decode the entire image into a second surface.
            and "exif" not in original.info
        ):
            decoded = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
            if decoded is not None and decoded.ndim == 3 and decoded.shape[2] == 4:
                return _split_bgra(decoded)
            del decoded
        # Full-resolution opaque photos can use the editor's BGR decoder
        # directly, without holding a full PIL surface and an RGB byte copy.
        if (
            scale == 1
            and not transparent
            and original.mode in ("RGB", "L")
            and (
                original.format == "JPEG"
                or (original.format == "PNG" and "exif" not in original.info)
            )
        ):
            data = np.fromfile(path, dtype=np.uint8)
            if original.format != "JPEG" or data[-2:].tobytes() == b"\xff\xd9":
                decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if decoded is not None:
                    return decoded, None
            del data
        if scale < 1 and original.format == "JPEG":
            original.draft("RGB", target)
        orientation = original.getexif().get(274)
        image = oriented_8bit(original, orientation)
        if original.format == "JPEG":
            # draft() changes the decoded size, so keep the pre-draft target.
            if orientation in (5, 6, 7, 8):
                target = target[::-1]
        else:
            # TIFF can report its oriented size before decoding. Swapping
            # width and height based on the tag again would stretch the photo.
            target = tuple(max(1, round(n * scale)) for n in image.size)
        mode = "RGBA" if transparent else "RGB"
        if image.mode != mode:
            image = image.convert(mode)
        if image.size != target:
            # Pillow resamples alpha in premultiplied form, avoiding coloured fringes.
            image = image.resize(target, Image.Resampling.LANCZOS, reducing_gap=2.0)
        pixels = np.asarray(image)
        alpha = pixels[..., 3].copy() if transparent else None
        bgr = cv2.cvtColor(
            pixels, cv2.COLOR_RGBA2BGR if transparent else cv2.COLOR_RGB2BGR
        )
    return bgr, alpha


def output_pixels(bgr, alpha, extension):
    """Preserve 8-bit alpha where supported. Composite over white otherwise."""
    if alpha is None:
        return bgr
    if extension.lower().lstrip(".") in ("png", "webp", "tif", "tiff"):
        return np.dstack((bgr, alpha))
    return flatten_pixels(bgr, alpha)


def blend_pixels(foreground, background, alpha):
    """Blend 8-bit colours in one tile using straight, unassociated alpha."""
    weight = alpha[..., None].astype(np.uint16)
    return ((foreground * weight + background * (255 - weight) + 127) // 255).astype(
        np.uint8
    )


def flatten_pixels(bgr, alpha, gray=255):
    # Editor buffers are shared with undo/redo. Never flatten them in place.
    output = np.empty_like(bgr)
    rows = max(1, 262144 // bgr.shape[1])
    for y in range(0, len(bgr), rows):
        strip = bgr[y : y + rows]
        output[y : y + rows] = blend_pixels(strip, gray, alpha[y : y + rows])
    return output


def checked_selection(channel):
    """Keep all 256 levels of a matte, including faint translucent shadows."""
    if not cv2.countNonZero(channel):
        raise ValueError("蒙版完全透明或全黑，请选择有可见区域的蒙版")
    return channel


def read_selection(path, shape):
    """Import a same-size mask. Prefer non-opaque alpha to grayscale."""
    h, w = shape
    with open_still(path) as source:
        # Check dimensions before allocating a large decoded surface. Rotated
        # inputs still need their final orientation verified below.
        if source.size not in ((w, h), (h, w)):
            raise ValueError(f"请选择与当前照片同尺寸的蒙版（{w}×{h}）")
        image = oriented_8bit(source, source.getexif().get(274))
        if image.size != (w, h):
            raise ValueError(f"请选择与当前照片同尺寸的蒙版（{w}×{h}）")
        if "A" not in image.getbands() and "transparency" in image.info:
            image = image.convert("RGBA")
        if "A" in image.getbands():
            channel = image.getchannel("A")
            if channel.getextrema()[0] < 255:
                return checked_selection(np.asarray(channel))
        # A native grayscale mask does not need a full-resolution BGR buffer.
        return checked_selection(
            np.asarray(image if image.mode == "L" else image.convert("L"))
        )
