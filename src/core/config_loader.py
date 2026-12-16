"""Read the optional automatic language-model preferences without loading weights."""

import json
import logging
from pathlib import Path

from .config import APP_HOME


def load_llm_config(config_path=None):
    """Invalid preferences should never enable a heavyweight backend by accident."""
    from ..ai.local_llm_analyzer import QWEN_REPO

    path = APP_HOME / "llm_config.json" if config_path is None else Path(config_path)
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict) or config.get("enabled") is not True:
            return {"enabled": False}

        model_name = config.get("model_name", QWEN_REPO)
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("请指定模型目录或本地缓存中的模型名称")
        local_path = path.parent / Path(model_name).expanduser()
        if local_path.is_dir():
            model_name = str(local_path.resolve())
        device = config.get("device", "auto")
        if device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError("device 仅支持 auto、cpu、cuda、mps")
        quantization = config.get("quantization", {})
        if (
            not isinstance(quantization, dict)
            or type(quantization.get("enabled", False)) is not bool
        ):
            raise ValueError("quantization.enabled 需要布尔值")
        max_memory = config.get("max_memory")
        if max_memory is not None and not isinstance(max_memory, dict):
            raise ValueError("max_memory 需要按设备指定")
        offload = config.get("offload_folder")
        if offload:
            offload = str((path.parent / Path(offload).expanduser()).resolve())
        return {
            "enabled": True,
            "model_name": model_name,
            "device": device,
            "quantization": quantization,
            "max_memory": max_memory,
            "offload_folder": offload,
        }
    except FileNotFoundError:
        return {"enabled": False}
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).warning("本地语言模型配置不可用，已停用：%s", exc)
        return {"enabled": False}
