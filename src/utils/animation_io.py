"""Animation encoders used by the desktop and programmatic camera API."""

import math
from pathlib import Path

import cv2
import numpy as np

from .publication import atomic_output


def _frames(frames, fps, progress, cancelled):
    if not frames or not math.isfinite(fps) or not 1 <= fps <= 100:
        raise ValueError("无效的动画或帧率")
    size = frames[0].shape[:2]
    for index, frame in enumerate(frames, 1):
        if cancelled():
            raise InterruptedError()
        if frame.shape[:2] != size or frame.dtype != np.uint8 or not frame.size:
            raise ValueError("动画帧必须是相同尺寸的 8 位图像")
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("动画帧需要灰度或三通道图像")
        yield frame
        if progress:
            progress(index)


def save_gif(frames, path, fps, *, progress=None, cancelled=lambda: False):
    from PIL import Image

    def images():
        for frame in _frames(frames, fps, progress, cancelled):
            yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    with atomic_output(path, cancelled=cancelled) as temporary:
        sequence = images()
        first = next(sequence)
        # GIF stores centiseconds. Round cumulative time to avoid per-frame drift.
        clock = [round(i * 100 / fps) for i in range(len(frames) + 1)]
        durations = [10 * (end - start) for start, end in zip(clock, clock[1:])]
        first.save(
            temporary,
            format="GIF",
            save_all=True,
            append_images=sequence,
            duration=durations,
            loop=0,
        )


def _verify_video(path, size, count, cancelled):
    # VideoWriter.write has no success return. A full decode also catches disk
    # exhaustion, unavailable codecs and dimension truncation on odd-sized frames.
    video = cv2.VideoCapture(str(path))
    try:
        for _ in range(count):
            if cancelled():
                raise InterruptedError()
            ok, frame = video.read()
            if not ok or frame.shape[:2] != size:
                raise OSError("无法完整读回视频，请检查磁盘空间或改用其他格式")
    finally:
        video.release()


def save_video(frames, path, fps, *, progress=None, cancelled=lambda: False):
    suffix = Path(path).suffix.lower()
    if suffix not in (".mp4", ".avi"):
        raise ValueError("请选择 MP4 或 AVI")
    sequence = _frames(frames, fps, progress, cancelled)
    first = next(sequence)
    h, w = first.shape[:2]
    if w % 2 or h % 2:
        raise ValueError("视频帧宽高须为偶数，以免编码器裁切画面")
    codec = cv2.VideoWriter_fourcc(*("MJPG" if suffix == ".avi" else "mp4v"))
    with atomic_output(path, cancelled=cancelled) as temporary:
        out = cv2.VideoWriter(str(temporary), codec, fps, (w, h))
        try:
            if not out.isOpened():
                raise OSError("视频编码器不可用或路径无法写入，请尝试其他格式")
            out.write(first)
            for frame in sequence:
                out.write(frame)
        finally:
            out.release()
        _verify_video(temporary, (h, w), len(frames), cancelled)
