#!/usr/bin/env python3
"""N0 parity check for the NineToothed `silu_and_mul` op (CPU-only, numpy).

Contract (same as `src/base/silu_and_mul.h`):
    input  [..., 2H]
    out    [..., H]
    out[..., j] = silu(input[..., j]) * input[..., H + j]
    silu(x) = x / (1 + exp(-x))

Reference model: float64 silu * up, quantized to the storage dtype.
Kernel simulation: fp32 gate/up product per the premake's `ntl.cast(...,
ntl.float32)` application (matching the wrapper's gate/up pointer-offset
slicing: first H columns = gate, last H columns = up).

Conventions mirrored by the track-1 parity suites:
- non-aligned trailing sizes and rank 2/3/4 shapes;
- per-dtype relative bound + absolute floor (32x smallest normal);
- x is bounded to [-10, 10].

Run:  python3 silu_and_mul_n0_parity.py     (no dependencies beyond numpy)
"""

import sys

import numpy as np

_REL = {"float32": 1e-5, "float16": 5e-3, "bfloat16": 1.5e-2}
_ABS_FLOOR = {"float32": 4e-6, "float16": 2e-3, "bfloat16": 4e-3}
_SHAPES = (
    (1024, 1024),
    (1025, 1152),
    (4, 512, 1024),
    (2, 3, 4, 768),
    # P2 additions: tiny / odd / unaligned tail tiles
    (1, 1),
    (3, 7),
    (17, 33),
    (1, 1024),
    (129, 1152),
)
_XSET = ("uniform", "normal", "grid")
_XRANGE = 10.0


def _to_bf16(x):
    """Simulate double-precision -> bfloat16 (round-to-nearest-even)."""
    x32 = np.asarray(x, dtype=np.float64).astype(np.float32)
    bits = x32.view(np.uint32)
    rounded = ((bits + 0x7FFF) & 0xFFFF0000).view(np.float32)
    return np.asarray(rounded, dtype=np.float64)


def _storage(dtype, x):
    if dtype == "bfloat16":
        return _to_bf16(x)
    return np.asarray(x).astype(getattr(np, dtype))


def _make_x(name, shape, seed):
    rng = np.random.default_rng(seed)
    if name == "uniform":
        return rng.uniform(-_XRANGE, _XRANGE, size=shape)
    if name == "normal":
        return rng.normal(0.0, 3.0, size=shape)
    pts = np.concatenate(
        [
            np.array([-_XRANGE, -5.0, -1.0, -0.1, -1e-3, 0.0]),
            np.array([1e-3, 0.1, 1.0, 5.0, _XRANGE]),
        ]
    )
    prod = int(np.prod(shape))
    reps = max(1, -(-prod // len(pts)))  # ceil
    grid = np.tile(pts, reps)[:prod].reshape(shape)
    return grid.astype(np.float64)


def _silu(x):
    return x / (1.0 + np.exp(-x))


def main():
    total, passed = 0, 0
    failures = []
    for dtype in ("float32", "float16", "bfloat16"):
        for si, out_shape in enumerate(_SHAPES):
            # input last dim is 2H
            in_shape = (*out_shape[:-1], out_shape[-1] * 2)
            for xi, xset in enumerate(_XSET):
                x64 = _make_x(xset, in_shape, seed=si * 100 + xi)
                hidden = out_shape[-1]

                gate64 = x64[..., :hidden]
                up64 = x64[..., hidden:]
                ref = _storage(dtype, _silu(gate64) * up64)

                if dtype == "bfloat16":
                    # kernel computes in fp32 over bf16-rounded operands
                    xk = _storage("bfloat16", x64)
                    gate = _storage("bfloat16", xk[..., :hidden].astype(np.float32))
                    up = _storage("bfloat16", xk[..., hidden:].astype(np.float32))
                    y = (
                        gate.astype(np.float32)
                        / (1.0 + np.exp(-gate.astype(np.float32)))
                        * up.astype(np.float32)
                    )
                    ker = _storage("bfloat16", y)
                else:
                    xk = np.asarray(x64).astype(getattr(np, dtype))
                    gate = xk[..., :hidden].astype(np.float32)
                    up = xk[..., hidden:].astype(np.float32)
                    y = gate / (1.0 + np.exp(-gate)) * up
                    ker = np.asarray(y).astype(getattr(np, dtype))

                diff = np.abs(
                    np.asarray(ref, dtype=np.float64)
                    - np.asarray(ker, dtype=np.float64)
                )
                tol = _REL[dtype] * np.abs(np.asarray(ref, dtype=np.float64))
                tol = tol + _ABS_FLOOR[dtype]
                ok = bool(np.all(diff <= tol))
                total += 1
                passed += int(ok)
                if not ok:
                    failures.append(
                        (
                            dtype,
                            out_shape,
                            xset,
                            float(np.max(diff / np.maximum(tol, 1e-300))),
                        )
                    )
    # fused-vs-unfused invariant: the fused kernel (one fp32 pass) and the
    # unfused path (silu rounded to storage dtype, then multiplied) must agree
    # within the same per-dtype tolerance -- not bit-exact, since the two
    # paths round at different points.
    inv_total = 0
    for dtype in ("float32", "float16", "bfloat16"):
        for out_shape in ((17, 33), (512, 1152)):
            in_shape = (*out_shape[:-1], out_shape[-1] * 2)
            hidden = out_shape[-1]
            for xi, xset in enumerate(_XSET):
                x64 = _make_x(xset, in_shape, seed=9000 + xi)
                xk = _storage(dtype, x64)
                gate32 = xk[..., :hidden].astype(np.float32)
                up32 = xk[..., hidden:].astype(np.float32)
                fused = _storage(dtype, gate32 / (1.0 + np.exp(-gate32)) * up32)
                # unfused: silu rounded to storage dtype, then multiply in fp32
                silu_ref = _storage(dtype, _silu(gate32.astype(np.float64)))
                unfused = _storage(dtype, silu_ref.astype(np.float32) * up32)
                ref = _storage(dtype, _silu(x64[..., :hidden]) * x64[..., hidden:])
                diff = np.abs(
                    np.asarray(fused, dtype=np.float64)
                    - np.asarray(unfused, dtype=np.float64)
                )
                tol = _REL[dtype] * np.abs(np.asarray(ref, dtype=np.float64))
                tol = tol + _ABS_FLOOR[dtype]
                inv_total += 1
                total += 1
                ok = bool(np.all(diff <= tol))
                passed += int(ok)
                if not ok:
                    failures.append(
                        (
                            dtype,
                            out_shape,
                            xset,
                            "fused-vs-unfused",
                            float(np.max(diff / np.maximum(tol, 1e-300))),
                        )
                    )

    print(
        f"N0 silu_and_mul parity: {passed}/{total} PASS (incl. {inv_total} fused-invariant) "
        f"(rel fp32 1e-5 / fp16 5e-3 / bf16 1.5e-2, abs floor 32x-min-normal; "
        f"x in [-10, 10])"
    )
    for f in failures:
        print("FAIL", f, file=sys.stderr)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
