"""Qwen3 TP8 Hygon decode, independent tiles of 128 keys and a stable FP32 reduction."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["Pages", "Stride", "Splits", "QStride"])
def split_q9(
    Q,
    K,
    V,
    Lens,
    Table,
    Output,
    M,
    Pages,
    Stride,
    Splits,
    Scale,
    QStride,
    TILE: tl.constexpr,
    PAGE: tl.constexpr,
):
    b = tl.program_id(1)
    i = tl.program_id(0)
    t = i * TILE
    n = tl.load(Lens + b)
    if t >= n:
        return
    page = tl.load(Table + b * Stride + t // PAGE)
    if (page < 0) | (page >= Pages):
        return
    a = tl.arange(0, 16)
    j = tl.arange(0, TILE)
    d = tl.arange(0, 128)
    qi = b * tl.multiple_of(QStride, 16) + (a[:, None] % 8) * 128 + d[None, :]
    kv = (page * PAGE + t % PAGE + j[:, None]) * 128 + d[None, :]
    q = tl.load(Q + qi)
    k = tl.load(K + kv)
    v = tl.load(V + kv)
    s = tl.dot(q, tl.trans(k)) * Scale
    s = tl.where((t + j)[None, :] < n, s, -float("inf"))
    m = tl.max(s, 1)
    prob = tl.exp(s - m[:, None])
    z = tl.sum(prob, 1)
    out = tl.dot(prob.to(v.dtype), v)
    idx = (b * Splits + i) * 8 + a
    tl.store(M + idx * 2, m, mask=a < 8)
    tl.store(M + idx * 2 + 1, z, mask=a < 8)
    tl.store(Output + idx[:, None] * 128 + d[None, :], out, mask=a[:, None] < 8)


@triton.jit(do_not_specialize=["Splits"])
def merge_q9(
    Output, M, Lens, Y, Splits, TILE: tl.constexpr, MAXS: tl.constexpr, C: tl.constexpr
):
    h = tl.program_id(0)
    b = tl.program_id(1)
    x = tl.program_id(2)
    n = tl.load(Lens + b)
    d = x * C + tl.arange(0, C)
    s = tl.arange(0, MAXS)
    active = (s * TILE < n) & (s < Splits)
    idx = (b * Splits + s) * 8 + h
    m = tl.load(M + idx * 2, mask=active, other=-float("inf"))
    z = tl.load(M + idx * 2 + 1, mask=active, other=0.0)
    o = tl.load(
        Output + idx[:, None] * 128 + d[None, :], mask=active[:, None], other=0.0
    )
    w = tl.exp(m - tl.max(m, 0))
    y = tl.sum(w[:, None] * o, 0) / tl.sum(w * z, 0)
    tl.store(Y + (b * 8 + h) * 128 + d, tl.where(n > 0, y, 0.0))
