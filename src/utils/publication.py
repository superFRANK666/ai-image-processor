"""Publish complete files, either exclusively or after explicit Save As."""

import errno
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def atomic_output(path, *, cancelled=lambda: False):
    """Give filename-based codecs a same-volume temporary file with the right suffix."""
    target = Path(path)
    if cancelled():
        raise InterruptedError()
    with NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as f:
        temporary = Path(f.name)
    try:
        yield temporary
        if not temporary.stat().st_size:
            raise OSError("导出文件为空")
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        if target.exists():
            temporary.chmod(target.stat().st_mode & 0o777)
        if cancelled():
            raise InterruptedError()
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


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
