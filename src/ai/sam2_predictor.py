"""Offline SAM 2 still-image prompts with one cached image per predictor."""

import json
from contextlib import nullcontext

import numpy as np

from ..core.runtime import models_enabled


def _mps_pooling():
    """Work around incorrect max-pooling of strided QKV slices in Torch 2.8 MPS."""
    from torch.nn import functional
    from torch.overrides import TorchFunctionMode

    class ContiguousPooling(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is functional.max_pool2d and args:
                args = (args[0].contiguous(), *args[1:])
            return func(*args, **(kwargs or {}))

    # This mode is local to the active thread. No global Torch functions or
    # other models are changed, even if the encoder raises an exception.
    return ContiguousPooling()


class Sam2Predictor:
    def __init__(self, folder):
        if not models_enabled():
            raise RuntimeError("本次启动已停用 AI 模型")
        if not (folder / "model.safetensors").is_file():
            raise RuntimeError("未安装 SAM 2，请运行 python -m src.models --only sam2")
        try:
            from transformers import Sam2Config, Sam2Model, Sam2Processor
        except (ImportError, RuntimeError, OSError) as exc:
            raise RuntimeError(
                "SAM 2 需要 Torch、torchvision 与支持该模型的 Transformers。"
                '请运行 python -m pip install "transformers>=4.57,<5"'
            ) from exc

        # The pinned video checkpoint contains the entire still-image model.
        # Load its three image components without the temporal memory modules.
        raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if raw.get("model_type") not in ("sam2", "sam2_video"):
            raise ValueError("模型配置与 SAM 2 不匹配")
        config = Sam2Config(
            vision_config=raw["vision_config"],
            prompt_encoder_config=raw["prompt_encoder_config"],
            mask_decoder_config=raw["mask_decoder_config"],
        )
        self.processor = Sam2Processor.from_pretrained(
            str(folder), local_files_only=True
        )
        model, loading = Sam2Model.from_pretrained(
            str(folder),
            config=config,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True,
        )
        if loading.get("missing_keys") or loading.get("mismatched_keys"):
            raise ValueError("SAM 2 缺少必要的模型参数，请重新检查本地文件")
        self.model = model.eval()
        self.reset_image()

    def reset_image(self):
        self._embeddings = None
        self._sizes = None

    def set_image(self, rgb):
        import torch
        from PIL import Image

        self.reset_image()
        with torch.inference_mode():
            inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
            values = inputs["pixel_values"].to(self.model.device)
            with _mps_pooling() if values.device.type == "mps" else nullcontext():
                self._embeddings = self.model.get_image_embeddings(values)
            self._sizes = [list(rgb.shape[:2])]

    def predict(
        self, *, box=None, point_coords=None, point_labels=None, multimask_output=True
    ):
        import torch

        if self._embeddings is None:
            raise ValueError("请先设置待分割的图片")
        if box is not None:
            prompts = {"input_boxes": [[box.tolist()]]}
        else:
            prompts = {
                "input_points": [[point_coords.tolist()]],
                "input_labels": [[point_labels.tolist()]],
            }
        with torch.inference_mode():
            inputs = self.processor(
                original_sizes=self._sizes, return_tensors="pt", **prompts
            )
            inputs.pop("original_sizes")
            result = self.model(
                image_embeddings=self._embeddings,
                multimask_output=multimask_output,
                **inputs.to(self.model.device),
            )
            scores = result.iou_scores.float().cpu().numpy().reshape(-1)
            logits = result.pred_masks.float().cpu()
            if not np.isfinite(scores).all() or not torch.isfinite(logits).all():
                raise RuntimeError("SAM 2 返回无效数值")
            masks = self.processor.post_process_masks(
                logits, original_sizes=self._sizes
            )[0]
            masks = masks.reshape(-1, *self._sizes[0]).numpy()
            if not len(scores) or len(masks) != len(scores):
                raise RuntimeError("SAM 2 返回的蒙版数量异常")
            return masks, scores, None
