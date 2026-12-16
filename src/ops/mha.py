"""Multi-Head Attention из ЛР №2. Вариант 2, H=8, D=64."""
import math
import os

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"

# ---------------------------------------------------------------------------
# 1. Golden-версия на PyTorch
# ---------------------------------------------------------------------------
class MHAParams:
    """Веса слоя: проекции Q, K, V и выходная проекция (как в nn.MultiheadAttention)."""

    def __init__(self, embed_dim, device, seed=0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        bound = 1.0 / math.sqrt(embed_dim)

        def u(*shape):
            return ((torch.rand(*shape, generator=g) * 2 - 1) * bound).to(device)

        self.wq, self.wk, self.wv, self.wo = (u(embed_dim, embed_dim) for _ in range(4))
        self.bq, self.bk, self.bv, self.bo = (u(embed_dim) for _ in range(4))


def mha_torch(x, p: MHAParams, num_heads):
    """Эталон: явная формула softmax(Q K^T / sqrt(d)) V в float32."""
    B, S, E = x.shape
    D = E // num_heads
    q = (x @ p.wq.T + p.bq).view(B, S, num_heads, D).transpose(1, 2)  # [B, H, S, D]
    k = (x @ p.wk.T + p.bk).view(B, S, num_heads, D).transpose(1, 2)
    v = (x @ p.wv.T + p.bv).view(B, S, num_heads, D).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)                 # [B, H, S, S]
    attn = torch.softmax(scores, dim=-1)
    o = (attn @ v).transpose(1, 2).reshape(B, S, E)                   # concat голов
    # В интерпретаторе считаем выходную проекцию точнее.
    dtype = torch.float64 if INTERPRET else o.dtype
    return torch.nn.functional.linear(
        o.to(dtype), p.wo.to(dtype), p.bo.to(dtype)
    ).to(o.dtype)


# ---------------------------------------------------------------------------
# 2. Triton-ядра
# ---------------------------------------------------------------------------
@triton.jit
def linear_kernel(
    a_ptr, w_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak, stride_wn, stride_wk, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """C[M, N] = A[M, K] @ W[N, K]^T + b[N]  (полносвязный слой)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn  # W^T-тайл [BK, BN]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] + k0 < K), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_k[:, None] + k0 < K) & (offs_n[None, :] < N), other=0.0)
        if a.dtype == tl.float64:
            acc += tl.sum(a[:, :, None] * w[None, :, :], axis=1)
        else:
            acc += tl.dot(a, w, input_precision="ieee").to(tl.float64)
        a_ptrs += BLOCK_K * stride_ak
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def attention_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    stride_b, stride_s, stride_h,          # шаги тензоров [B, S, H, D] (D непрерывна)
    H, S, scale,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """
    Внимание для одной пары (batch, head) и блока из BLOCK_M запросов.
    Алгоритм FlashAttention: K/V обходятся блоками, softmax считается
    «онлайн» (бегущий максимум m_i и сумма l_i), матрица S x S в память не пишется.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    base = b * stride_b + h * stride_h

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(q_ptr + base + offs_m[:, None] * stride_s + offs_d[None, :],
                mask=offs_m[:, None] < S, other=0.0)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for n0 in range(0, S, BLOCK_N):
        cols = n0 + offs_n
        kv_mask = cols[:, None] < S
        k = tl.load(k_ptr + base + cols[:, None] * stride_s + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(v_ptr + base + cols[:, None] * stride_s + offs_d[None, :], mask=kv_mask, other=0.0)

        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale       # [BM, BN]
        qk = tl.where(cols[None, :] < S, qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_new[:, None])
        alpha = tl.exp(m_i - m_new)                                        # пересчёт старых сумм
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(o_ptr + base + offs_m[:, None] * stride_s + offs_d[None, :], acc,
             mask=offs_m[:, None] < S)


# ---------------------------------------------------------------------------
# 3. Python-обёртки (wrapper) над ядрами
# ---------------------------------------------------------------------------
def triton_linear(x2d, w, b, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32):
    M, K = x2d.shape
    N = w.shape[0]
    out = torch.empty((M, N), device=x2d.device, dtype=torch.float32)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    linear_kernel[grid](
        x2d, w, b, out, M, N, K,
        x2d.stride(0), x2d.stride(1), w.stride(0), w.stride(1), out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return out


def triton_attention(q, k, v, BLOCK_M=64, BLOCK_N=64):
    """q, k, v: [B, S, H, D], непрерывные. Возвращает [B, S, H, D]."""
    B, S, H, D = q.shape
    o = torch.empty_like(q)
    grid = (triton.cdiv(S, BLOCK_M), B * H)
    attention_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2),
        H, S, 1.0 / math.sqrt(D),
        HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )
    return o


def mha_triton(x, p: MHAParams, num_heads):
    """Слой MHA целиком на Triton-ядрах: 3 проекции -> attention -> выходная проекция."""
    B, S, E = x.shape
    D = E // num_heads
    x2d = x.reshape(B * S, E)
    # [B*S, E] -> [B, S, H, D] — только view, головы читаются ядром через шаги
    q = triton_linear(x2d, p.wq, p.bq).view(B, S, num_heads, D)
    k = triton_linear(x2d, p.wk, p.bk).view(B, S, num_heads, D)
    v = triton_linear(x2d, p.wv, p.bv).view(B, S, num_heads, D)
    o = triton_attention(q, k, v)                                   # [B, S, H, D]
    dtype = torch.float64 if INTERPRET else torch.float32
    return triton_linear(o.view(B * S, E).to(dtype), p.wo.to(dtype), p.bo).view(B, S, E)
