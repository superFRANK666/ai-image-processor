"""Resumable, digest-pinned downloads for the two camera models."""

import hashlib
import http.client
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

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


def matches(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest() == digest


def download(url, target: Path, size, digest, *, attempts=4, timeout=30, delay=1):
    """Keep incomplete bytes across runs. Publish only verified files."""
    if matches(target, size, digest):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(attempts):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            if matches(part, size, digest):
                part.replace(target)
                return
            part.unlink()
            offset = 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status == 206:
                    expected = f"bytes {offset}-{size - 1}/{size}"
                    if response.headers.get("Content-Range") != expected:
                        part.unlink(missing_ok=True)
                        raise ConnectionError("下载分段范围不匹配")
                elif response.status == 200:
                    offset = 0  # Server ignored Range. Restart instead of appending.
                else:
                    raise ConnectionError(f"Unexpected HTTP status {response.status}")
                with part.open("ab" if offset else "wb") as stream:
                    for block in iter(lambda: response.read(64 * 1024), b""):
                        if stream.tell() + len(block) > size:
                            raise ConnectionError("文件大于预期大小")
                        stream.write(block)
            if part.stat().st_size != size:
                raise ConnectionError("下载中断")
            if not matches(part, size, digest):
                part.unlink()
                raise ConnectionError("SHA-256 校验失败")
            part.replace(target)
            return
        except (
            urllib.error.URLError,
            ConnectionError,
            TimeoutError,
            http.client.HTTPException,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
                if exc.code == 416:
                    part.unlink(missing_ok=True)
                elif exc.code < 500 and exc.code not in (408, 429):
                    raise
            if attempt + 1 == attempts:
                raise
            logging.warning("%s 下载失败 (%s)，将重试", target.name, exc)
            time.sleep(min(delay * 2**attempt, 10))


def install_model(root, name):
    base, files = FILES[name]
    for filename, (size, digest) in files.items():
        download(base + filename, Path(root) / name / filename, size, digest)
