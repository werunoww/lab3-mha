"""ЛР3: тесты LayerNorm — эталон torch.nn, PyTorch против Triton, границы B=1 и S=65."""

import pytest
import torch
import torch.nn as nn
import triton

from src.ops.layernorm import LayerNorm, layernorm_triton

D = 64
EPS = 1e-5

# (B, S): B=1 и S=65 — граничные; B=8, S=128 — основная конфигурация A.
SHAPES = [(1, 65), (8, 128)]
KINDS = ["zeros", "large", "random"]


def make_input(shape, kind, device):
    """Нули, большие значения (±1e4) и случайные."""
    if kind == "zeros":
        return torch.zeros(shape[0], shape[1], D, device=device)
    if kind == "large":
        return (torch.rand(shape[0], shape[1], D, device=device) * 2 - 1) * 1e4
    return torch.randn(shape[0], shape[1], D, device=device)


def same_weights(nn_ref, ours):
    """Переносит веса учебного слоя в независимый torch.nn.LayerNorm."""
    with torch.no_grad():
        nn_ref.weight.copy_(ours.weight)
        nn_ref.bias.copy_(ours.bias)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", SHAPES, ids=["B1_S65", "A_B8_S128"])
def test_layernorm_torch_matches_nn(shape, kind, device, tolerance):
    """Формула учебного слоя совпадает с независимым torch.nn.LayerNorm."""
    x = make_input(shape, kind, device)
    ours = LayerNorm(D, EPS).to(device)
    ref = nn.LayerNorm(D, EPS).to(device)
    same_weights(ref, ours)
    with torch.no_grad():
        expected = ref(x)
        actual = ours(x)
    torch.testing.assert_close(actual, expected,
                               rtol=tolerance["rtol"], atol=tolerance["atol"])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", SHAPES, ids=["B1_S65", "A_B8_S128"])
def test_layernorm_triton_matches_pytorch(shape, kind, device, tolerance):
    """Triton против PyTorch и torch.nn на одинаковых весах."""
    x = make_input(shape, kind, device)
    ours = LayerNorm(D, EPS).to(device)
    ref = nn.LayerNorm(D, EPS).to(device)
    same_weights(ref, ours)
    with torch.no_grad():
        expected_nn = ref(x)
        expected_torch = ours(x)
    actual = layernorm_triton(x, ours)
    torch.testing.assert_close(actual, expected_nn,
                               rtol=tolerance["rtol"], atol=tolerance["atol"])
    torch.testing.assert_close(actual, expected_torch,
                               rtol=tolerance["rtol"], atol=tolerance["atol"])


def test_layernorm_triton_noncontiguous_input(device, tolerance):
    """Непрерывный вход: (8, 128, D) после transpose."""
    x = torch.randn(128, 8, D, device=device).transpose(0, 1)
    assert x.shape == (8, 128, D) and not x.is_contiguous()
    ours = LayerNorm(D, EPS).to(device)
    ref = nn.LayerNorm(D, EPS).to(device)
    same_weights(ref, ours)
    with torch.no_grad():
        expected_nn = ref(x)
        expected_torch = ours(x)
    actual = layernorm_triton(x, ours)
    torch.testing.assert_close(actual, expected_nn,
                               rtol=tolerance["rtol"], atol=tolerance["atol"])
    torch.testing.assert_close(actual, expected_torch,
                               rtol=tolerance["rtol"], atol=tolerance["atol"])


def test_layernorm_triton_rejects_bad_shape(device):
    """Несовпадающий и нулевой размер признаков дают ValueError."""
    model = LayerNorm(D, EPS).to(device)
    with pytest.raises(ValueError):
        layernorm_triton(torch.randn(4, 16, D + 8, device=device), model)
    empty_model = LayerNorm(0).to(device)
    with pytest.raises(ValueError):
        layernorm_triton(torch.empty(4, 0, device=device), empty_model)
