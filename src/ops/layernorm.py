import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Нормализация по последнему измерению (учебная реализация)."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.weight + self.bias


import triton
import triton.language as tl


@triton.jit
def norm_kernel(X, W, B, Y, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    offsets = row * D + cols
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, 0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, 0) / D
    w = tl.load(W + cols, mask=mask, other=0.0)
    b = tl.load(B + cols, mask=mask, other=0.0)
    tl.store(Y + offsets, diff / tl.sqrt(var + eps) * w + b, mask=mask)


def layernorm_triton(x, model):
    """Инференс FP32 по последнему измерению, одна программа на строку."""
    d = x.shape[-1]
    if d != model.weight.numel() or d == 0:
        raise ValueError("Размер признаков не соответствует LayerNorm")
    x = x.contiguous()
    out = torch.empty_like(x)
    norm_kernel[(x.numel() // d,)](x, model.weight, model.bias, out, model.eps,
                                  d, triton.next_power_of_2(d))
    return out
