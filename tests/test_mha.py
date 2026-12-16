"""ЛР3: тесты MHA — эталон torch.nn, PyTorch против Triton, границы B=1 и S=65."""

import pytest
import torch
import torch.nn as nn
import triton

from src.ops.mha import MHAParams, mha_torch, mha_triton

H = 8
D = 64
E = H * D  # 512

# (имя, B, S): A — основная конфигурация; B=1 и S=65 — граничные случаи.
SHAPES = [
    ("A_B8_S128", 8, 128),
    ("B1_S128", 1, 128),
    ("B8_S65", 8, 65),
    ("B1_S65", 1, 65),
]
KINDS = ["zeros", "large", "random"]
# Прогоны Triton: конфигурация A и граница B=1/S=65 на всех видах значений.
TRITON_SHAPES = [("A_B8_S128", 8, 128), ("B1_S65", 1, 65)]


def make_input(batch, seq, kind, device):
    """Нули, большие значения (±1e4) и случайные."""
    if kind == "zeros":
        return torch.zeros(batch, seq, E, device=device)
    if kind == "large":
        return (torch.rand(batch, seq, E, device=device) * 2 - 1) * 1e4
    return torch.randn(batch, seq, E, device=device)


def make_weights(device):
    """Одинаковые веса для всех реализаций одного теста."""
    return MHAParams(E, device, seed=0)


def make_nn_reference(p, device):
    """Независимый эталон torch.nn.MultiheadAttention с теми же весами."""
    mha = nn.MultiheadAttention(E, H, dropout=0.0, bias=True, batch_first=True).to(device)
    with torch.no_grad():
        mha.in_proj_weight.copy_(torch.cat([p.wq, p.wk, p.wv], dim=0))
        mha.in_proj_bias.copy_(torch.cat([p.bq, p.bk, p.bv], dim=0))
        mha.out_proj.weight.copy_(p.wo)
        mha.out_proj.bias.copy_(p.bo)
    mha.eval()
    return mha


def nn_forward(mha, x):
    out, _ = mha(x, x, x, need_weights=False)
    return out


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", SHAPES, ids=[s[0] for s in SHAPES])
def test_mha_torch_matches_nn(shape, kind, device, tolerance):
    """mha_torch против независимого torch.nn.MultiheadAttention."""
    _, batch, seq = shape
    x = make_input(batch, seq, kind, device)
    p = make_weights(device)
    expected = nn_forward(make_nn_reference(p, device), x)
    actual = mha_torch(x, p, H)
    torch.testing.assert_close(actual, expected,
                               rtol=tolerance["rtol"], atol=tolerance["atol"])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", TRITON_SHAPES, ids=[s[0] for s in TRITON_SHAPES])
def test_mha_triton_matches_pytorch(shape, kind, device, tolerance):
    """Triton против PyTorch и torch.nn на одинаковых весах."""
    _, batch, seq = shape
    x = make_input(batch, seq, kind, device)
    p = make_weights(device)
    expected_torch = mha_torch(x, p, H)
    expected_nn = nn_forward(make_nn_reference(p, device), x)
    actual = mha_triton(x, p, H)
    torch.testing.assert_close(actual, expected_torch,
                               rtol=tolerance["rtol"], atol=tolerance["atol"])
    torch.testing.assert_close(actual, expected_nn,
                               rtol=tolerance["rtol"], atol=tolerance["atol"])


def test_mha_triton_batch1_config_a_length(device, tolerance):
    """B=1 при длине последовательности конфигурации A."""
    for kind in KINDS:
        x = make_input(1, 128, kind, device)
        p = make_weights(device)
        actual = mha_triton(x, p, H)
        expected = mha_torch(x, p, H)
        torch.testing.assert_close(actual, expected,
                                   rtol=tolerance["rtol"], atol=tolerance["atol"])


def test_mha_triton_seq65_batch8(device, tolerance):
    """S=65 при B>1: хвост блока под маской."""
    for kind in KINDS:
        x = make_input(8, 65, kind, device)
        p = make_weights(device)
        actual = mha_triton(x, p, H)
        expected = mha_torch(x, p, H)
        torch.testing.assert_close(actual, expected,
                                   rtol=tolerance["rtol"], atol=tolerance["atol"])
