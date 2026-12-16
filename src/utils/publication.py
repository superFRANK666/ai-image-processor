"""Publish complete files without replacing an existing file or symlink."""

import errno
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _write(stream, data):
    if stream.write(data) != memoryview(data).nbytes:
        raise OSError("磁盘写入不完整")
    stream.flush()
    os.fsync(stream.fileno())


def write_new(target: Path, data):
    """Exclusive final name even when two exporters race for the same path."""
    temp = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temp = Path(stream.name)
            _write(stream, data)
        try:
            os.link(temp, target)
            return
        except OSError as exc:
            if exc.errno not in (
                errno.EPERM,
                errno.EACCES,
                errno.ENOTSUP,
                errno.ENOSYS,
                errno.EXDEV,
            ) and getattr(exc, "winerror", None) not in (1, 50):
                raise
        # Some removable drives and shares do not support hard links.
        # 'xb' still reserves the name exclusively, but is not atomic to readers.
        destination = target.open("xb")
        try:
            with destination:
                _write(destination, data)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
