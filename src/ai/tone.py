"""Histogram and master RGB curve shared by the editor and offline export."""

import cv2
import numpy as np

MAX_POINTS = 17
MAX_SAMPLES = 256 * 1024
IDENTITY = [(0, 0), (255, 255)]


def histograms(image, alpha=None):
    """Return 256-bin luminance, R, G, B counts. Ignore invisible pixels."""
    h, w = image.shape[:2]
    if h * w > MAX_SAMPLES:
        # One deterministic sample from each stratum. A regular grid alone
        # can miss an entire colour on patterned fabrics or a checkerboard.
        boundaries = np.linspace(0, h * w, MAX_SAMPLES + 1, dtype=np.int64)
        indices = np.random.default_rng(73).integers(boundaries[:-1], boundaries[1:])
        y, x = np.divmod(indices, w)
        image = image[y, x]
        if alpha is not None:
            alpha = alpha[y, x]
    if alpha is not None:
        image = image[alpha > 0]
    if not image.size:
        return np.zeros((4, 256), dtype=np.int64)
    pixels = image.reshape(-1, 1, 3)
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    return np.stack(
        [
            np.bincount(channel.ravel(), minlength=256)
            for channel in (gray, pixels[..., 2], pixels[..., 1], pixels[..., 0])
        ]
    )


def auto_curve(luminance):
    """Stretch a limited range using the 1st and 99th percentiles.

    Keep a toe and shoulder for outliers, cap the stretch in low-key and
    high-key scenes, and leave nearly flat images alone.
    """
    cumulative = luminance.cumsum()
    if not cumulative[-1]:
        return None
    low, high = np.searchsorted(
        cumulative, (cumulative[-1] - 1) * np.array([0.01, 0.99]), side="right"
    )
    if high - low < 24:
        return None
    black, white = min(48, int(low)), max(207, int(high))
    points = [(0, 0)]
    if black > 6:
        points.append((black, 4))
    if white < 249:
        points.append((white, 251))
    points.append((255, 255))
    return points if len(points) > 2 else None


def validate_curve(points):
    if not isinstance(points, (list, tuple)) or not 2 <= len(points) <= MAX_POINTS:
        raise ValueError(f"曲线需要 2 到 {MAX_POINTS} 个控制点")
    result = []
    for point in points:
        if (
            not isinstance(point, (list, tuple))
            or len(point) != 2
            or not all(type(n) is int and 0 <= n <= 255 for n in point)
            or (result and point[0] <= result[-1][0])
        ):
            raise ValueError("曲线坐标必须是 0 到 255 的整数，输入值必须递增")
        result.append(tuple(point))
    if result[0][0] != 0 or result[-1][0] != 255:
        raise ValueError("曲线的输入必须覆盖 0 到 255")
    return result


def curve_lut(points):
    x, y = zip(*validate_curve(points))
    return np.rint(np.interp(np.arange(256), x, y)).astype(np.uint8)
