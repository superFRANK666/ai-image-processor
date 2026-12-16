"""Generate bounded grading parameters from a local text model, without photos."""

import json
import logging
import os
import re
from pathlib import Path
from threading import Lock

from ..core.config import MODELS_DIR
from ..core.runtime import low_memory, models_enabled, torch_device

logger = logging.getLogger(__name__)
QWEN_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_DESCRIPTION = 512


def _unique(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("模型结果包含重复字段")
    return values


def checked_result(result):
    """Keep unsupported, non-finite or out-of-range model values out of the editor."""
    from ..core.recipes import RANGES, validate_params
    from .nlp_color_parser import ColorGradingParams

    if not isinstance(result, dict) or type(result.get("is_color_related")) is not bool:
        raise ValueError("模型未明确判断是否为调色描述")
    changes = result.get("parameters", {})
    if not result["is_color_related"]:
        # Some instruct models use an empty string for "no parameters".
        # Never turn a negative classification into a fallback edit.
        changes = {}
    elif not isinstance(changes, dict):
        raise TypeError("模型未返回可用的调色参数")
    elif not changes or not changes.keys() <= RANGES.keys():
        raise ValueError("模型调色参数为空或包含未知字段")
    validate_params({**ColorGradingParams().to_dict(), **changes})
    return {
        "is_color_related": result["is_color_related"],
        "parameters": changes.copy(),
        "reasoning": str(result.get("reasoning", ""))[:200],
    }


def decode_result(text):
    """Accept one plain or Markdown-wrapped JSON object."""
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence[1]
    try:
        data = json.loads(text, object_pairs_hook=_unique)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("模型返回的 JSON 不完整或格式错误") from exc
    return checked_result(data)


def _cuda_limits(limits):
    if not isinstance(limits, dict):
        raise TypeError("max_memory 必须按设备指定内存上限")
    result = {}
    for key, value in limits.items():
        if key == "gpu":
            key = 0
        elif isinstance(key, str) and key.isdigit():
            key = int(key)
        if (
            not (type(key) is int and key >= 0 or key in ("cpu", "disk"))
            or key in result
        ):
            raise ValueError("max_memory 中的设备编号无效或重复")
        result[key] = value
    return result


def _precision(torch, device, source):
    """Choose attention and weight precision locally, without changing Torch defaults."""
    if Path(source).name == Path(QWEN_REPO).name:
        if device == "cpu" and low_memory():
            return torch.bfloat16, {}
        if device == "mps":
            # On Apple M5 with Torch 2.8, SDPA predicted unrelated first tokens
            # and FP16 eager attention produced NaN logits on the same input.
            try:
                torch.empty(1, dtype=torch.bfloat16, device="mps")
            except (TypeError, RuntimeError) as exc:
                raise RuntimeError(
                    "当前 MPS 环境无法使用 BF16，请加 --cpu 启动编辑器"
                ) from exc
            return torch.bfloat16, {"attn_implementation": "eager"}
        if device == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16, {}
    return (torch.float32 if device == "cpu" else torch.float16), {}


class LocalLLMColorAnalyzer:
    """Local text inference. Keep at most one generation active per model."""

    SYSTEM_PROMPT = """你是照片调色助手。将文字要求转换为一个 JSON 对象，不解释。只输出需要调整的参数。parameters 是扁平字典，每个参数值必须是数字，不得嵌套。不要调整用户要求保持不变的项目。
各参数的含义和范围
temperature 色温 -100 到 100，负数偏冷蓝，正数偏暖黄
tint 色调 -100 到 100，负数偏绿，正数偏品红
exposure 曝光 -2 到 2，正数提亮，负数压暗
contrast 对比度 0.5 到 2，默认 1
saturation 饱和度 0 到 2，默认 1，黑白为 0
vibrance 自然饱和度 -100 到 100
clarity 清晰度 -100 到 100
highlights 高光 -100 到 100，负数压低亮部
shadows 阴影 -100 到 100，正数提亮暗部
例如「黄昏的金色阳光」输出 {"is_color_related":true,"parameters":{"temperature":35,"saturation":1.15,"exposure":0.1}}
例如「清冷的蓝色海面」输出 {"is_color_related":true,"parameters":{"temperature":-30,"tint":-5,"saturation":1.1}}
例如「压低亮部，保留暗部细节」输出 {"is_color_related":true,"parameters":{"highlights":-20,"shadows":15}}
无关问题、非调色请求输出 {"is_color_related":false}"""
    JSON_PREFIX = '{"is_color_related":'

    def __init__(
        self,
        model_name=QWEN_REPO,
        device="auto",
        quantization_config=None,
        max_memory=None,
        offload_folder=None,
        *,
        lazy=False,
        standard_only=False,
    ):
        if not models_enabled():
            raise RuntimeError("本次启动已停用 AI 模型")
        self.model_name = model_name
        self.device = device
        self.quantization_config = quantization_config or {}
        self.max_memory = max_memory
        self.offload_folder = offload_folder
        self.standard_only = standard_only
        self.model = None
        self.tokenizer = None
        self._lock = Lock()
        if not lazy:
            self._load_model()

    def _source(self, cancelled):
        if self.standard_only:
            from ..utils.model_download import matches, model_spec

            folder, _, files = model_spec(MODELS_DIR, "qwen")
            if not all(
                matches(folder / name, *spec, cancelled=cancelled)
                for name, spec in files.items()
            ):
                raise RuntimeError(
                    "标准 Qwen 文件缺失或与校验值不符。请先备份自定义权重，"
                    "再运行 python -m src.models --only qwen"
                )
            return str(folder)
        path = Path(self.model_name).expanduser()
        installed = MODELS_DIR / path.name
        if path.is_dir():
            return str(path)
        if not path.is_absolute() and (installed / "config.json").is_file():
            return str(installed)
        return self.model_name

    def _load_model(self, cancelled=lambda: False):
        if not models_enabled():
            raise RuntimeError("本次启动已停用 AI 模型")
        source = self._source(cancelled)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, __version__
        except (ImportError, OSError) as exc:
            raise RuntimeError("本地语言模型需要 Torch 与 Transformers") from exc

        device = torch_device(torch) if self.device == "auto" else self.device
        if os.environ.get("AIP_DEVICE") == "cpu":
            device = "cpu"
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError(f"不支持的推理设备 {device}")
        if device != "cuda" and (
            self.quantization_config.get("enabled")
            or self.max_memory
            or self.offload_folder
        ):
            raise ValueError("当前量化与内存分配配置需要 CUDA，未尝试全精度加载")
        kwargs = {"local_files_only": True, "trust_remote_code": False}
        if self.standard_only:
            kwargs["use_safetensors"] = True
        dtype, precision_options = _precision(torch, device, source)
        kwargs.update(precision_options)
        version = tuple(int(s) for s in __version__.split(".")[:2])
        kwargs["dtype" if version >= (4, 56) else "torch_dtype"] = dtype

        if device == "cuda":
            if self.quantization_config.get("enabled"):
                from transformers import BitsAndBytesConfig

                bits = self.quantization_config.get("bits", 4)
                if bits not in (4, 8):
                    raise ValueError("CUDA 量化仅支持 4 位或 8 位")
                precision = self.quantization_config.get("compute_dtype", "float16")
                if precision not in ("float16", "float32", "bfloat16"):
                    raise ValueError("不支持的量化计算精度")
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=bits == 4,
                    load_in_8bit=bits == 8,
                    bnb_4bit_compute_dtype=getattr(torch, precision),
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            if self.max_memory:
                kwargs["max_memory"] = _cuda_limits(self.max_memory)
            if self.offload_folder:
                kwargs["offload_folder"] = self.offload_folder
            if (
                self.max_memory
                or self.offload_folder
                or "quantization_config" in kwargs
            ):
                kwargs["device_map"] = "auto"

        if cancelled():
            raise InterruptedError()
        tokenizer = AutoTokenizer.from_pretrained(
            source, local_files_only=True, trust_remote_code=False
        )
        if cancelled():
            raise InterruptedError()
        model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
        if cancelled():
            raise InterruptedError()
        if "device_map" not in kwargs:
            model = model.to(device)
        if device == "cpu" and dtype == torch.bfloat16:
            from .cpu_llm import compact_qwen

            compact_qwen(model)
        model = model.eval()
        device = model.get_input_embeddings().weight.device.type
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        logger.info("本地语言模型已加载，输入设备 %s", self.device)

    def analyze(self, description, *, cancelled=lambda: False):
        """Return validated parameters or raise. Unrelated requests are a valid result."""
        if not isinstance(description, str) or not description.strip():
            raise ValueError("请输入调色描述")
        if len(description) > MAX_DESCRIPTION:
            raise ValueError(f"调色描述请限制在 {MAX_DESCRIPTION} 字以内")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("模型正在分析另一条调色指令")
        try:
            if cancelled():
                raise InterruptedError()
            if self.model is None:
                self._load_model(cancelled)
            if cancelled():
                raise InterruptedError()
            return self._generate(description.strip(), cancelled)
        finally:
            self._lock.release()

    def _generate(self, description, cancelled):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return cancelled()

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": description},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Prefill only the schema. The model still decides whether to grade.
        prompt += self.JSON_PREFIX
        values = self.tokenizer([prompt], return_tensors="pt", add_special_tokens=False)
        target = self.model.get_input_embeddings().weight.device
        inputs = {name: value.to(target) for name, value in values.items()}
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                stopping_criteria=StoppingCriteriaList([Cancel()]),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        if cancelled():
            raise InterruptedError()
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        return decode_result(self.JSON_PREFIX + response)

    def unload(self):
        """Release model and tokenizer after a running generation has finished."""
        with self._lock:
            loaded = self.model is not None
            self.model = self.tokenizer = None
            if loaded and self.device in ("cuda", "mps"):
                import torch

                if self.device == "cuda":
                    torch.cuda.empty_cache()
                else:
                    torch.mps.empty_cache()

    def get_memory_usage(self):
        """Report process and accelerator usage in GiB when available."""
        usage = {}
        if self.model is not None:
            import torch

            if self.device == "cuda":
                usage.update(
                    gpu_allocated=torch.cuda.memory_allocated() / 1024**3,
                    gpu_reserved=torch.cuda.memory_reserved() / 1024**3,
                    gpu_max_allocated=torch.cuda.max_memory_allocated() / 1024**3,
                )
            elif self.device == "mps":
                usage["gpu_allocated"] = torch.mps.current_allocated_memory() / 1024**3
        try:
            import psutil

            usage["cpu_rss"] = psutil.Process().memory_info().rss / 1024**3
        except ImportError:
            pass
        return usage
