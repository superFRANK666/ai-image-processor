"""Read-only, offline checks for model files and the selected Torch device."""

from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

from ..utils.model_download import ENCODER_FILES, FILES, matches
from .config import APP_HOME, IMAGE_INDEX_DIR, MODELS_DIR

ENCODERS = {key: item["repo"] for key, item in ENCODER_FILES.items()}
OPTIONAL = {"qwen": "Qwen/Qwen2.5-1.5B-Instruct", "sam2": "facebook/sam2-hiera-tiny"}
SNAPSHOTS = {**ENCODERS, **OPTIONAL}
MODELS = {
    "mobile-sam": ("MobileSAM", "主体分割", ("torch", "torchvision", "timm")),
    "depth-anything-small": ("Depth Anything", "单图深度", ("torch", "transformers")),
    "clip": ("CLIP", "图像检索", ("sentence_transformers",)),
    "multilingual": ("多语言 CLIP", "中文搜图，需 CLIP", ("sentence_transformers",)),
    "minilm": ("MiniLM", "语义调色", ("sentence_transformers",)),
    "qwen": ("Qwen 2.5", "可选，需启用配置", ("torch", "transformers")),
    "sam2": ("SAM 2", "仅供下载，未接入相机", ()),
}
LABELS = {
    "verified": "SHA-256 通过",
    "present": "发现配置与权重",
    "missing": "未安装",
    "partial": "文件不完整",
    "mismatch": "与标准版本不同",
    "unreadable": "读取失败",
}


def _pinned(folder, key, cancelled):
    files = FILES[key][1] if key in FILES else ENCODER_FILES[key]["files"]
    total = sum(size for size, _ in files.values())
    received = 0
    missing, different, parts = [], [], []
    for name, (size, digest) in files.items():
        path = folder / name
        if matches(path, size, digest, cancelled=cancelled):
            received += size
            continue
        if path.is_file():
            different.append(name)
        else:
            missing.append(name)
        part = path.with_name(path.name + ".part")
        if part.is_file():
            length = part.stat().st_size
            if length <= size:
                received += length
                parts.append(f"{part.name} 已接收 {length:,} 字节")
            else:
                parts.append(f"{part.name} 超出预期大小，需重新下载")
    details = []
    if different:
        state = "mismatch"
        details.append("大小或校验值不同，请先备份自定义权重：" + "、".join(different))
    elif missing:
        state = "partial" if received or parts else "missing"
    else:
        state = "verified"
        details.append(f"已核对 {len(files)} 个标准文件的大小与 SHA-256")
    if missing:
        details.append(
            f"缺少 {len(missing)} 个文件，包括 " + "、".join(missing[:2])
            if len(missing) > 2
            else "缺少 " + "、".join(missing)
        )
    details.extend(parts)
    return {
        "state": state,
        "detail": "。".join(details),
        "received_bytes": received,
        "expected_bytes": total,
    }


def _snapshot(folder):
    if not folder.exists():
        return {"state": "missing", "detail": "当前目录中未发现模型"}
    config = any((folder / name).is_file() for name in ("config.json", "modules.json"))
    weights = any(
        p.is_file() and p.stat().st_size for p in folder.rglob("*.safetensors")
    )
    if config and weights:
        return {"state": "present", "detail": "仅检查配置和权重是否存在，未验证完整性"}
    return {"state": "partial", "detail": "缺少模型配置或 safetensors 权重"}


def inspect_model(root, key, *, cancelled=lambda: False):
    name, purpose, packages = MODELS[key]
    folder = Path(root) / (key if key in FILES else SNAPSHOTS[key].split("/")[-1])
    try:
        info = (
            _pinned(folder, key, cancelled)
            if key in FILES or key in ENCODERS
            else _snapshot(folder)
        )
    except InterruptedError:
        raise
    except OSError as exc:
        info = {"state": "unreadable", "detail": str(exc)}
    return {
        "key": key,
        "name": name,
        "purpose": purpose,
        "path": str(folder),
        "missing_packages": [p for p in packages if find_spec(p) is None],
        **info,
    }


def measured(expected, run):
    start = perf_counter()
    try:
        actual, metrics = run()
    except Exception as exc:  # noqa: BLE001 - report a broken optional backend separately
        return {"state": "failed", "detail": str(exc) or type(exc).__name__}
    duration = round((perf_counter() - start) * 1000)
    ok = actual == expected
    label = "通过" if ok else f"未使用首选设备 {expected.upper()}"
    return {
        "state": "passed" if ok else "fallback",
        "device": actual,
        "elapsed_ms": duration,
        "detail": f"{label} · {actual.upper()} · {duration} ms",
        **metrics,
    }


def report(
    keys=None,
    *,
    probe_camera=False,
    probe_encoders=False,
    cancelled=lambda: False,
    progress=None,
):
    import cv2

    from .runtime import low_memory, models_enabled, torch_device

    rows = []
    for key in keys or MODELS:
        if cancelled():
            raise InterruptedError()
        rows.append(inspect_model(MODELS_DIR, key, cancelled=cancelled))
        if progress:
            progress(len(rows))
    enabled = models_enabled()
    device, version = "cpu", None
    torch_threads = None
    if enabled:
        try:
            import torch

            device = torch_device(torch)
            version = str(torch.__version__)
            torch_threads = torch.get_num_threads()
        except (ImportError, OSError, RuntimeError, AttributeError):
            pass
    visuals = {}
    completed = 0
    for row in rows:
        if cancelled():
            raise InterruptedError()
        key = row["key"]
        if not (
            (probe_camera and key in FILES) or (probe_encoders and key in ENCODERS)
        ):
            continue
        if not enabled:
            row["probe"] = {"state": "skipped", "detail": "本次启动已停用 AI 模型"}
        elif row["state"] != "verified":
            row["probe"] = {
                "state": "skipped",
                "detail": "未通过标准文件校验，已跳过",
            }
        elif key in FILES:
            from .camera_probe import probe

            row["probe"] = probe(key, device)
        else:
            from .encoder_probe import probe_encoder

            row["probe"] = probe_encoder(key, row["path"], device, visuals)
        completed += 1
        if progress:
            progress(len(rows) + completed)
    return {
        "app_home": str(APP_HOME),
        "models_dir": str(MODELS_DIR),
        "index_dir": str(IMAGE_INDEX_DIR),
        "torch_version": version,
        "torch_threads": torch_threads,
        "opencv_threads": cv2.getNumThreads(),
        "models_enabled": enabled,
        "preferred_device": device,
        "low_memory": low_memory(),
        "models": rows,
    }
