"""TP8 fused expert projections specialized for rows aligned to 16."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["Pairs"])
def moe9_gate(
    X, W, Sorted, Experts, Total, A, Pairs, BN: tl.constexpr, BK: tl.constexpr
):
    group = tl.program_id(1)
    if group * 16 >= tl.load(Total):
        return
    e = tl.load(Experts + group)
    if (e < 0) | (e >= 128):
        return
    p = tl.load(Sorted + group * 16 + tl.arange(0, 16))
    valid = (p >= 0) & (p < Pairs)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    ix = X + (p // 8)[:, None] * 4096 + k[None, :]
    iw = W + ((e * 384 + n[:, None]) * 4096 + k[None, :])
    gate = tl.zeros((16, BN), dtype=tl.float32)
    up = tl.zeros((16, BN), dtype=tl.float32)
    for t in range(4096 // BK):
        x = tl.load(ix + t * BK, valid[:, None], 0.0)
        g = tl.load(iw + t * BK)
        u = tl.load(iw + t * BK + 192 * 4096)
        gate = tl.dot(x, tl.trans(g), gate)
        up = tl.dot(x, tl.trans(u), up)
    a = gate.to(X.dtype.element_ty).to(tl.float32)
    b = up.to(X.dtype.element_ty).to(tl.float32)
    y = a * tl.sigmoid(a) * b
    tl.store(A + p[:, None] * 192 + n[None, :], y, valid[:, None])


@triton.jit(do_not_specialize=["Pairs"])
def moe9_down(A, W, Sorted, Experts, Total, P, Output, Pairs, BN: tl.constexpr):
    group = tl.program_id(1)
    if group * 16 >= tl.load(Total):
        return
    e = tl.load(Experts + group)
    if (e < 0) | (e >= 128):
        return
    p = tl.load(Sorted + group * 16 + tl.arange(0, 16))
    valid = (p >= 0) & (p < Pairs)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, 64)
    accum = tl.zeros((16, BN), dtype=tl.float32)
    for t in tl.static_range(3):
        a = tl.load(A + p[:, None] * 192 + t * 64 + k[None, :], valid[:, None], 0.0)
        w = tl.load(W + (e * 4096 + n[:, None]) * 192 + t * 64 + k[None, :])
        accum = tl.dot(a, tl.trans(w), accum)
    prob = tl.load(P + p, valid, 0.0)
    tl.store(
        Output + p[:, None] * 4096 + n[None, :], accum * prob[:, None], valid[:, None]
    )


@triton.jit(do_not_specialize=["Pairs"])
def moe9_partial(
    X,
    W,
    Sorted,
    Experts,
    Total,
    P,
    Pairs,
    BN: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
):
    group = tl.program_id(1)
    sid = tl.program_id(2)
    if group * 16 >= tl.load(Total):
        return
    e = tl.load(Experts + group)
    if (e < 0) | (e >= 128):
        return
    p = tl.load(Sorted + group * 16 + tl.arange(0, 16))
    valid = (p >= 0) & (p < Pairs)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK) + sid * (4096 // S)
    ix = X + (p // 8)[:, None] * 4096 + k[None, :]
    iw = W + ((e * 384 + n[:, None]) * 4096 + k[None, :])
    gate = tl.zeros((16, BN), dtype=tl.float32)
    up = tl.zeros((16, BN), dtype=tl.float32)
    for t in range(4096 // (BK * S)):
        x = tl.load(ix + t * BK, valid[:, None], 0.0)
        g = tl.load(iw + t * BK)
        u = tl.load(iw + t * BK + 192 * 4096)
        gate = tl.dot(x, tl.trans(g), gate)
        up = tl.dot(x, tl.trans(u), up)
    idx = P + (p[:, None] * S + sid) * 384 + n[None, :]
    tl.store(idx, gate, valid[:, None])
    tl.store(idx + 192, up, valid[:, None])


@triton.jit
def moe9_silu(P, A, S: tl.constexpr):
    i = tl.program_id(0)
    n = (i // 3) * 384 * S + (i % 3) * 64 + tl.arange(0, 64)
    partial = tl.load(P + n)
    r = tl.load(P + n + 192)
    for j in tl.static_range(1, S):
        partial += tl.load(P + n + 384 * j)
        r += tl.load(P + n + 192 + 384 * j)
    x = partial.to(A.dtype.element_ty).to(tl.float32)
    y = r.to(A.dtype.element_ty).to(tl.float32)
    tl.store(A + i * 64 + tl.arange(0, 64), x * tl.sigmoid(x) * y)
