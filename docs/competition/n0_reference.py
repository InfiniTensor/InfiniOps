"""N0 对拍参考实现（CPU / numpy / float64）。

用途：在没有 GPU、没有 ntops 的环境下先把 LayerNorm / GELU-tanh / 融合残差
LayerNorm 的"语义 + 误差界"钉死；真机 kernel 出来后换掉这里的实现即可复用同一套
用例与容差（见 README）。

约定
- 所有算子只对最后一维 C 做归约，输入形状 (..., C)；w/b 形状 (C,)。
- variance 用 biased 口径（除以 C），与 torch.nn.LayerNorm / HF 一致。
- 含 inf/nan 的输入一律抛 ValueError（显式拒绝，不做静默传播）。
- 本模块不做任何性能承诺，只做数值语义。
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "DTYPE_TOL",
    "layer_norm",
    "gelu_tanh",
    "fused_add_layer_norm",
    "fused_add_layer_norm_residual",
    "to_dtype",
]

# dtype 模拟的误差界（按 max|ref| 归一后的相对误差）。来源见 README。
DTYPE_TOL = {"fp32": 1e-5, "bf16": 1e-2, "fp16": 1e-3}

_GELU_C = (2.0 / math.pi) ** 0.5


def _require_finite(**named):
    for name, arr in named.items():
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"input '{name}' contains inf/nan; rejected explicitly")


def _as_lastdim(x, w, b):
    x = np.asarray(x, dtype=np.float64)
    c = x.shape[-1]
    w = np.asarray(w, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if w.shape != (c,) or b.shape != (c,):
        raise ValueError(f"w/b must be ({c},), got {w.shape}/{b.shape}")
    return x, w, b, c


def layer_norm(x, w, b, eps):
    """y = (x - mean) / sqrt(var + eps) * w + b；两遍法（先 mean 再 var）。"""
    x, w, b, _ = _as_lastdim(x, w, b)
    _require_finite(x=x, w=w, b=b)
    if not (eps > 0.0):
        raise ValueError(f"eps must be > 0, got {eps}")
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)  # biased
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu_tanh(x):
    """与 HF `gelu_pytorch_tanh` 同口径：0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))。"""
    x = np.asarray(x, dtype=np.float64)
    _require_finite(x=x)
    return 0.5 * x * (1.0 + np.tanh(_GELU_C * (x + 0.044715 * x * x * x)))


def fused_add_layer_norm(x, r, w, b, eps):
    """融合语义：layernorm(x + r)。

    刻意用"单遍累加"求 mean/var（s1、s2 各一次归约，与真实 fused kernel 的写法同形），
    而 `layer_norm` 用"两遍法"。两条路径数学等价、数值顺序不同，因此
    `fused_add_layer_norm(x, r) == layer_norm(x + r)` 是一个非平凡的不变式，
    可以真实地暴露融合带来的误差。
    """
    y, _ = fused_add_layer_norm_residual(x, r, w, b, eps)
    return y


def fused_add_layer_norm_residual(x, r, w, b, eps, dtype=None):
    """融合语义（含 residual 输出）：返回 (y, residual_out)。

    对应设计稿附录 B.3 application 口径：
    - dtype=None：fp64 语义，residual_out = x + r（精确），统计量基于 x+r。
    - dtype 给定（模拟 kernel 存储精度）：
      1. sum = fp32(x) + fp32(r)；residual_out = cast(sum, dtype) 回写；
      2. mean/var 统计基于**回写后的 rounded 值**（保证 residual_out 与 LN 输入逐位一致）；
      3. y = cast((rounded−mean)·rsqrt(var+eps)·w + b, dtype)。
    单遍累加（s1/s2）口径与 `fused_add_layer_norm` 相同。
    """
    x, w, b, c = _as_lastdim(x, w, b)
    r = np.asarray(r, dtype=np.float64)
    _require_finite(x=x, r=r, w=w, b=b)
    if r.shape != x.shape:
        raise ValueError(f"residual shape {r.shape} != x shape {x.shape}")
    if not (eps > 0.0):
        raise ValueError(f"eps must be > 0, got {eps}")
    if dtype is None:
        xr = x + r
        base = xr
    else:
        sum32 = np.asarray(x, dtype=np.float32) + np.asarray(r, dtype=np.float32)
        base = to_dtype(sum32, dtype)  # B.3.1：回写 rounded，统计量基于它
    s1 = base.sum(axis=-1, keepdims=True)
    s2 = (base * base).sum(axis=-1, keepdims=True)
    mu = s1 / c
    var = np.maximum(s2 / c - mu * mu, 0.0)  # 单遍法的抵消风险在此被 clamp 住
    y = (base - mu) / np.sqrt(var + eps) * w + b
    if dtype is not None:
        y = to_dtype(y, dtype)  # B.3.3：主输出按存储精度回写
    return y, base


def _to_bf16_bits(x):
    """float32 → bfloat16 的 round-to-nearest-even，再还原为 float64。"""
    f32 = np.asarray(x, dtype=np.float32)
    u = f32.view(np.uint32).copy()
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u.view(np.float32).astype(np.float64)


def to_dtype(x, dtype):
    """把张量"存成"指定 dtype 再取回 float64，用于模拟存储精度损失。

    - 'fp32'：np.float32 往返。
    - 'fp16'：np.float16 往返（|x| > 65504 会溢出成 inf，调用方需自行保证范围）。
    - 'bf16'：按 float32 位模式截断到高 16 位（RNE），numpy 无 bfloat16 类型。
    """
    key = str(dtype).lower()
    x = np.asarray(x)
    if key in ("fp32", "float32"):
        return np.asarray(x, dtype=np.float32).astype(np.float64)
    if key in ("fp16", "float16", "half"):
        return np.asarray(x, dtype=np.float16).astype(np.float64)
    if key in ("bf16", "bfloat16"):
        return _to_bf16_bits(x)
    raise ValueError(f"unsupported dtype '{dtype}'")


# 注：部分内容可能由AI生成
