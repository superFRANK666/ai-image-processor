"""Bound temporary weight conversions for the optional Qwen CPU preset."""

import torch
from torch import nn
from torch.nn import functional as F

# Cast at most 64 MiB of weights per matmul, including the large tied output head.
MAX_FLOAT_WEIGHTS = 16 * 1024 * 1024


class _CPUProjection(nn.Module):
    """Share the original BF16 weights. Run linear algebra on FP32 activations."""

    def __init__(self, layer):
        super().__init__()
        self.weight, self.bias = layer.weight, layer.bias
        self.in_features = layer.in_features
        self.out_features = layer.out_features

    def forward(self, inputs):
        rows = max(1, MAX_FLOAT_WEIGHTS // self.in_features)
        bias = self.bias.float() if self.bias is not None else None
        x = inputs.float()
        if rows >= self.out_features:
            return F.linear(x, self.weight.float(), bias)
        chunks = []
        for start in range(0, self.out_features, rows):
            block = slice(start, start + rows)
            part = bias[block] if bias is not None else None
            chunks.append(F.linear(x, self.weight[block].float(), part))
        return torch.cat(chunks, dim=-1)


def _float_embeddings(module, args, output):
    return output.float()


def compact_qwen(model):
    """Adapt just this CPU instance before inference, preserving tied parameters."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if type(child) is nn.Linear:
                setattr(parent, name, _CPUProjection(child))
        if type(parent).__name__ in ("Qwen2RMSNorm", "Qwen2RotaryEmbedding"):
            parent.float()
    model.get_input_embeddings().register_forward_hook(_float_embeddings)
