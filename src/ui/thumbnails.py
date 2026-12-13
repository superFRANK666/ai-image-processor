"""Bounded background decoding shared by all library views."""

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Qt, QSize
from PySide6.QtGui import QImage, QImageReader

from ..core.runtime import low_memory

_pool = QThreadPool()
_pool.setMaxThreadCount(1 if low_memory() else 2)


class _Result(QObject):
    ready = Signal(str, QImage)


class _Decode(QRunnable):
    def __init__(self, key, path, size):
        super().__init__()
        self.result = _Result()
        self.key = key
        self.path = path
        self.size = size

    def run(self):
        reader = QImageReader(self.path)
        reader.setAutoTransform(True)
        original = reader.size()
        if original.isValid():
            reader.setScaledSize(
                original.scaled(QSize(self.size, self.size), Qt.KeepAspectRatio)
            )
        image = reader.read()
        if image.isNull():
            # Some Qt builds ship without WebP/TIFF plugins.
            from ..utils.image_io import imread
            import cv2

            data = imread(self.path)
            if data is not None:
                h, w = data.shape[:2]
                scale = self.size / max(h, w)
                data = cv2.resize(
                    data, (max(1, round(w * scale)), max(1, round(h * scale)))
                )
                h, w = data.shape[:2]
                image = QImage(
                    data.data, w, h, data.strides[0], QImage.Format_BGR888
                ).copy()
        self.result.ready.emit(self.key, image)


def load_thumbnail(key, path, size, callback):
    job = _Decode(key, path, size)
    job.result.ready.connect(callback, Qt.QueuedConnection)
    _pool.start(job)
