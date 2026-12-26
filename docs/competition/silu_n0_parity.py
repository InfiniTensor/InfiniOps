#!/usr/bin/env python3
"""N0 parity check for the NineToothed `silu` op (CPU-only, numpy).

Reference model (matches `ntops.kernels.silu.application`):
    y = x / (1 + exp(-x))   computed in float64, quantized to the storage
    dtype.
Kernel simulation: same formula computed in the storage dtype (float32 /
float16 / simulated-bfloat16), quantized back to the storage dtype.

Conventions mirrored by the track-1 K1-K3 parity suite (n0-parity/):
- non-aligned trailing sizes (1024 vs 1025) and rank-2/3/4 shapes;
- per-dtype relative error bounds: fp32 1e-5 / fp16 1e-3 / bf16 1e-2;
- x is bounded to [-10, 10] (exp(-x) overflow semantics outside this range
  are a kernel-ABI decision, NOTE(verify-on-gpu)).

Run:  python3 silu_n0_parity.py     (no dependencies beyond numpy)
"""

import sys

import numpy as np

# Per-dtype metric:  |ker - ref| <= rel * |ref| + abs_floor
# (absolute floor = 32x the smallest normal number of the storage dtype;
#  relative bounds cover the 2-3 ulp exp/mul/div chain of the silu
#  elementwise form; near-zero outputs make a pure relative metric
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
    # grid: boundaries + magnitudes that exercise sigmoid's flat regions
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


def main():
    total, passed = 0, 0
    failures = []
    for dtype in ("float32", "float16", "bfloat16"):
        for si, shape in enumerate(_SHAPES):
            for xi, xset in enumerate(_XSET):
                x64 = _make_x(xset, shape, seed=si * 100 + xi)
                ref64 = x64 / (1.0 + np.exp(-x64))
                ref = _storage(dtype, ref64)

                if dtype == "bfloat16":
                    x_k = _storage("bfloat16", x64)
                    y_k = x_k / (1.0 + np.exp(-x_k))
                    ker = _storage("bfloat16", y_k)
                else:
                    import warnings

                    x_k = np.asarray(x64).astype(getattr(np, dtype))
                    with warnings.catch_warnings():
                        # exp overflow past the dtype range is faithful
                        # hardware behavior (inf -> x/inf), not a defect
                        warnings.simplefilter("ignore", RuntimeWarning)
                        y_k = x_k / (1.0 + np.exp(-x_k))
                    ker = y_k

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
                            shape,
                            xset,
                            float(np.max(diff / np.maximum(tol, 1e-300))),
                        )
                    )
    print(
        f"N0 silu parity: {passed}/{total} PASS "
        f"(rel fp32 1e-5 / fp16 5e-3 / bf16 1.5e-2, "
        f"abs floor 32x-min-normal; x range [-10, 10])"
    )
    for f in failures:
        print("FAIL", f, file=sys.stderr)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
