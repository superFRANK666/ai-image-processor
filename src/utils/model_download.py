"""Resumable, digest-pinned downloads of local model files."""

import errno
import hashlib
import http.client
import json
import logging
import os
import shutil
import ssl
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

ENCODER_FILES = json.loads(
    Path(__file__).with_name("encoder_files.json").read_text(encoding="utf-8")
)
OPTIONAL_FILES = json.loads(
    Path(__file__).with_name("optional_files.json").read_text(encoding="utf-8")
)
RANGE_SIZE = 32 * 1024 * 1024

DEPTH_URL = "https://huggingface.co/LiheYoung/depth-anything-small-hf/resolve/25216a913fa218ccb7d58cce818d52b728b6c1f6/"
SAM_URL = "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/a509aac54fdd7af59f843135f2f7cee307283c88/weights/"
SAM_HASH = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
FILES = {
    "depth-anything-small": (
        DEPTH_URL,
        {
            "config.json": (
                954,
                "5f6dc7e8173d30d32c9e033e8e7c67236416d69b6e35b1bad374a1a4fa78fef5",
            ),
            "preprocessor_config.json": (
                437,
                "533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
            ),
            "model.safetensors": (
                99173660,
                "7997c812d8964a741eec21e6816ec2db1e442b5109ea2e7db26dcb03c9060ef0",
            ),
        },
    ),
    "mobile-sam": (SAM_URL, {"mobile_sam.pt": (40728226, SAM_HASH)}),
}


def matches(path, size, digest, *, cancelled=lambda: False):
    if not path.is_file() or path.stat().st_size != size:
        return False
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            if cancelled():
                raise InterruptedError()
            checksum.update(block)
    return checksum.hexdigest() == digest


@contextmanager
def _download_slot(target, timeout):
    """Serialize writers of a shared .part file, including separate CLI processes."""
    # Keep one stable lock inode. Unlinking it could let another process lock
    # a new inode while an existing waiter is using the old one.
    lock = target.with_name("." + target.name + ".lock")
    deadline = time.monotonic() + timeout
    with lock.open("a+b") as stream:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"另一任务正在下载 {target.name}，请稍后重试"
                    ) from exc
                time.sleep(0.05)
        # The OS releases the lock when the descriptor closes, even on errors.
        yield


def download(
    url,
    target: Path,
    size,
    digest,
    *,
    attempts=4,
    timeout=30,
    delay=1,
    cache=None,
    progress=None,
):
    """Keep incomplete bytes across runs. Publish only verified files."""
    if attempts < 1:
        raise ValueError("至少需要一次下载尝试")
    if matches(target, size, digest):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with _download_slot(target, timeout):
        if matches(target, size, digest):
            return
        part = target.with_name(target.name + ".part")
        if cache and not part.exists():
            # The previous installer used Hub's local_dir cache. Reuse only
            # partial files keyed by the exact LFS digest, leaving its cache intact.
            for candidate in cache.glob(f"*.{digest}.incomplete"):
                if candidate.is_file() and 0 < candidate.stat().st_size <= size:
                    shutil.copyfile(candidate, part)
                    break
        _resume(url, target, size, digest, attempts, timeout, delay, progress)


def _resume(url, target, size, digest, attempts, timeout, delay, progress):
    part = target.with_name(target.name + ".part")
    failures = 0
    high_water = part.stat().st_size if part.exists() else 0
    last_report = time.monotonic() - 5
    whole_file = False
    while failures < attempts:
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            if matches(part, size, digest):
                part.replace(target)
                return
            part.unlink()
            offset = 0
        end = min(size, offset + RANGE_SIZE) if size > 4 * RANGE_SIZE else size
        headers = {"Accept-Encoding": "identity"}
        if whole_file:
            end = size
        elif end < size:
            headers["Range"] = f"bytes={offset}-{end - 1}"
        elif offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status == 206:
                    expected = f"bytes {offset}-{end - 1}/{size}"
                    if response.headers.get("Content-Range") != expected:
                        raise ConnectionError("下载分段范围不匹配")
                elif response.status == 200:
                    # A server may ignore Range. Drain the already saved prefix
                    # without truncating it if another disconnect occurs.
                    remaining = offset
                    while remaining:
                        block = response.read(min(64 * 1024, remaining))
                        if not block:
                            raise ConnectionError("下载中断")
                        remaining -= len(block)
                    end = size
                else:
                    raise ConnectionError(f"Unexpected HTTP status {response.status}")
                with part.open("ab" if offset else "wb") as stream:
                    for block in iter(lambda: response.read(64 * 1024), b""):
                        if stream.tell() + len(block) > end:
                            raise ConnectionError("分段大于预期大小")
                        stream.write(block)
                        if progress and time.monotonic() - last_report >= 5:
                            progress(target, stream.tell(), size)
                            last_report = time.monotonic()
            if part.stat().st_size != end:
                raise ConnectionError("下载中断")
            if end < size:
                # Do not count completed chunks against the network retry budget.
                if end > high_water:
                    high_water = end
                    failures = 0
                continue
            if not matches(part, size, digest):
                part.unlink()
                raise ConnectionError("SHA-256 校验失败")
            part.replace(target)
            return
        except (
            urllib.error.URLError,
            ssl.SSLError,
            ConnectionError,
            TimeoutError,
            http.client.HTTPException,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
                if exc.code == 416:
                    whole_file = True
                elif exc.code < 500 and exc.code not in (408, 429):
                    raise
            failures += 1
            # An interrupted response can still have delivered many megabytes.
            # Reset backoff only on new progress, never on a repeated offset.
            position = part.stat().st_size if part.is_file() else 0
            if position >= high_water + 1024 * 1024:
                failures = 1
                high_water = position
            if failures >= attempts:
                raise
            logger.warning("%s 下载失败 (%s)，将重试", target.name, exc)
            time.sleep(min(delay * 2 ** (failures - 1), 10))


def model_spec(root, name):
    """Share one set of paths, revisions and hashes with offline diagnostics."""
    if name in FILES:
        base, files = FILES[name]
        destination = Path(root) / name
    else:
        pin = ENCODER_FILES[name] if name in ENCODER_FILES else OPTIONAL_FILES[name]
        base = f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/"
        files = pin["files"]
        destination = Path(root) / pin["repo"].split("/")[-1]
    return destination, base, files


def install_model(root, name, *, progress=None):
    destination, base, files = model_spec(root, name)
    for filename, (size, digest) in files.items():
        cache = destination / ".cache/huggingface/download" / Path(filename).parent
        download(
            base + filename,
            destination / filename,
            size,
            digest,
            cache=cache,
            progress=progress,
        )
