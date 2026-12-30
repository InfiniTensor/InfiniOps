#!/usr/bin/env python3
"""N0 对拍自检（CPU / numpy，无需 GPU、无需 ntops）。

跑法：
    python3 n0_parity.py --selftest

覆盖：dtype 误差界 / 边界用例 / 融合不变式 / 退化形状。
只报"通过项数 / 失败项数"，不含任何性能结论。
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from n0_reference import (
    DTYPE_TOL,
    fused_add_layer_norm,
    fused_add_layer_norm_residual,
    gelu_tanh,
    layer_norm,
    to_dtype,
)

CS = (
    1152,
    768,
    1000,
)  # 1152 = MiniCPM-V-2_6 vision_config.hidden_size；其余为非 2 幂/非对齐
BS = (1, 2)
NS = (1, 7, 1024, 1025)
EPSS = (1e-6, 1e-5, 1e-12)
DTYPES = ("fp32", "bf16", "fp16")

OPS = {
    "layer_norm": lambda t, eps: layer_norm(t["x"], t["w"], t["b"], eps),
    "gelu_tanh": lambda t, eps: gelu_tanh(t["x"]),
    "fused_add_layer_norm": lambda t, eps: fused_add_layer_norm(
        t["x"], t["r"], t["w"], t["b"], eps
    ),
}


class Runner:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.failures = []

    def case(self, group, name, fn):
        try:
            fn()
            self.passed += 1
            return True
        except Exception as exc:  # noqa: BLE001 - 自检需要收集所有失败而非中断
            self.failed += 1
            msg = f"{type(exc).__name__}: {exc}"
            self.failures.append((group, name, msg))
            return False

    def summary(self):
        total = self.passed + self.failed
        print()
        for group, name, msg in self.failures:
            print(f"  [FAIL] ({group}) {name} -> {msg}")
        print(f"合计 {total} 项：通过 {self.passed} 项 / 失败 {self.failed} 项")


def make_tensors(c, b, n, seed):
    rng = np.random.default_rng(seed)
    return {
        "x": rng.standard_normal((b, n, c)),
        "r": 0.5 * rng.standard_normal((b, n, c)),
        "w": 1.0 + 0.02 * rng.standard_normal(c),
        "b": 0.01 * rng.standard_normal(c),
    }


def quantize(t, dtype):
    return {k: to_dtype(v, dtype) for k, v in t.items()}


def rel_err(sim, ref):
    ref = np.asarray(ref, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)
    denom = max(float(np.max(np.abs(ref))), 1e-300)
    return float(np.max(np.abs(sim - ref))) / denom


def assert_rel(sim, ref, tol, tag):
    err = rel_err(sim, ref)
    assert err <= tol, f"{tag}: rel={err:.3e} > tol={tol:.1e}"
    return f"rel={err:.3e} (tol={tol:.1e})"


def assert_shapes(sim, ref):
    assert np.shape(sim) == np.shape(ref), f"shape {np.shape(sim)} != {np.shape(ref)}"
    assert np.all(np.isfinite(sim)), "output contains inf/nan"


def expect_value_error(fn, tag):
    try:
        fn()
    except ValueError:
        return "raised ValueError as expected"
    raise AssertionError(f"{tag}: 未抛出 ValueError（inert 静默通过）")


# ---------------------------------------------------------------- 组 1：dtype 误差界
def group_dtype_bounds(run):
    for c in CS:
        for b in BS:
            for n in NS:
                seed = c * 1000 + b * 100 + n
                t = make_tensors(c, b, n, seed)
                for op_name, op in OPS.items():
                    ref = op(t, 1e-6)
                    for dtype in DTYPES:
                        tol = DTYPE_TOL[dtype]

                        def fn(
                            op=op,
                            t=t,
                            ref=ref,
                            dtype=dtype,
                            tol=tol,
                            tag=f"C={c} B={b} N={n} {op_name} {dtype}",
                        ):
                            sim = op(quantize(t, dtype), 1e-6)
                            assert_shapes(sim, ref)
                            return assert_rel(sim, ref, tol, tag)

                        run.case("1-dtype", f"C={c} B={b} N={n} {op_name} {dtype}", fn)


# ---------------------------------------------------------------- 组 2：边界用例
def group_boundary(run):
    def zero_input_finite(c, eps):
        def fn():
            w = np.ones(c)
            b = np.zeros(c)
            x = np.zeros((2, 7, c))
            y = layer_norm(x, w, b, eps)
            assert np.all(np.isfinite(y)), "全零输入产生 inf/nan"
            assert_rel(y, b, 1e-12, f"zero-input C={c} eps={eps}")
            yf = fused_add_layer_norm(x, x, w, b, eps)
            assert np.all(np.isfinite(yf)), "融合路径全零输入产生 inf/nan"
            return f"eps={eps} 全零输入保持有限且等于 bias"

        return fn

    for c in CS:
        for eps in EPSS:
            run.case(
                "2-boundary", f"zero-input C={c} eps={eps}", zero_input_finite(c, eps)
            )

    def eps_guard(eps):
        def fn():
            return expect_value_error(
                lambda: layer_norm(np.ones((1, 4, 8)), np.ones(8), np.zeros(8), eps),
                f"eps={eps}",
            )

        return fn

    for eps in (0.0, -1e-6):
        run.case("2-boundary", f"非正 eps 拒绝 eps={eps}", eps_guard(eps))

    def nonfinite_reject(op_name, key, bad):
        def fn():
            t = make_tensors(1152, 1, 7, 2026)
            t[key] = t[key].copy()
            arr = t[key].reshape(-1)
            arr[3] = bad
            op = OPS[op_name]
            return expect_value_error(lambda: op(t, 1e-6), f"{op_name} {key}={bad}")

        return fn

    for op_name in OPS:
        for bad in (np.nan, np.inf):
            run.case(
                "2-boundary",
                f"拒绝非有限输入 {op_name} nan/inf={bad}",
                nonfinite_reject(op_name, "x", bad),
            )
    run.case(
        "2-boundary",
        "拒绝非有限 residual (fused)",
        nonfinite_reject("fused_add_layer_norm", "r", np.nan),
    )
    run.case(
        "2-boundary",
        "拒绝非有限 weight (layer_norm)",
        nonfinite_reject("layer_norm", "w", np.nan),
    )

    def nonalign_case():
        """C=1000（1000 % 64 != 0）非对齐尾块：与**独立**的直写 numpy 参考比对。

        旧版本是把 `layer_norm(...)` 与自身比较（tol=0），只能证明确定性、
        抓不到任何错误；这里改成直接按定义算一遍，作为独立实现对照。
        """
        assert 1000 % 64 != 0 and 768 % 64 == 0
        t = make_tensors(1000, 1, 1025, 7)
        x, w, b = t["x"], t["w"], t["b"]
        eps = 1e-6
        # 独立参考：按 LayerNorm 定义直写（biased var），与 n0_reference 不同代码路径
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
        ref = (x - mu) / np.sqrt(var + eps) * w + b
        return assert_rel(
            layer_norm(x, w, b, eps),
            ref,
            1e-12,
            "C=1000 非对齐（1000%64!=0）vs 独立 numpy 参考",
        )

    run.case("2-boundary", "C=1000 非 2 幂/非对齐形状可跑", nonalign_case)


# ---------------------------------------------------------------- 组 3：融合不变式
def group_fused_invariant(run):
    for c in CS:
        for b in BS:
            for n in NS:
                t = make_tensors(c, b, n, c * 7 + b * 3 + n)
                base = layer_norm(t["x"] + t["r"], t["w"], t["b"], 1e-6)

                def fn_f64(t=t, base=base, tag=f"C={c} B={b} N={n} fp64"):
                    got = fused_add_layer_norm(t["x"], t["r"], t["w"], t["b"], 1e-6)
                    assert_shapes(got, base)
                    return assert_rel(got, base, 1e-12, tag)

                run.case("3-fused", f"fused==ln(x+r) C={c} B={b} N={n} fp64", fn_f64)

                for dtype in DTYPES:

                    def fn(
                        t=t,
                        base=base,
                        dtype=dtype,
                        tol=DTYPE_TOL[dtype],
                        tag=f"C={c} B={b} N={n} {dtype}",
                    ):
                        q = quantize(t, dtype)
                        got = fused_add_layer_norm(q["x"], q["r"], q["w"], q["b"], 1e-6)
                        expected = layer_norm(q["x"] + q["r"], q["w"], q["b"], 1e-6)
                        assert_shapes(got, expected)
                        return assert_rel(got, expected, tol, tag)

                    run.case("3-fused", f"fused==ln(x+r) C={c} B={b} N={n} {dtype}", fn)


# ---------------------------------------------------------------- 组 4：退化与不变性
def group_degenerate(run):
    def zero_param(c):
        def fn():
            t = make_tensors(c, 2, 7, 11)
            y = layer_norm(t["x"], np.zeros(c), np.zeros(c), 1e-6)
            assert np.all(y == 0.0), (
                f"zero w/b 应输出全零，实际 max={np.max(np.abs(y)):.3e}"
            )
            yf = fused_add_layer_norm(t["x"], t["r"], np.zeros(c), np.zeros(c), 1e-6)
            assert np.all(yf == 0.0), "zero w/b 融合路径应输出全零"
            return "全零权重/偏置输出全零"

        return fn

    def n1(c):
        # LN 只对最后一维 C 归约：N=1（单 token）时 var 不为 0，非退化，
        # 真正的单元素退化是归约维 C=1（var≡0 → 输出恒等于 bias）。
        def fn():
            t = make_tensors(c, 2, 7, 12345)
            full = layer_norm(t["x"], t["w"], t["b"], 1e-6)
            single = layer_norm(t["x"][:, 0:1, :], t["w"], t["b"], 1e-6)
            assert np.array_equal(single, full[:, 0:1, :]), (
                "N=1 切片应与整批中同一 token 逐位一致（per-token 归约）"
            )
            assert np.all(np.isfinite(single)), "N=1 输出含 inf/nan"
            return "单 token 切片与整批逐位一致"

        return fn

    def c1():
        def fn():
            rng = np.random.default_rng(77)
            x = rng.standard_normal((2, 5, 1))  # 归约维只有 1 个元素
            w = np.ones(1)
            b = np.array([0.25])
            y = layer_norm(x, w, b, 1e-6)
            assert_shapes(y, x)
            return assert_rel(y, np.broadcast_to(b, y.shape), 1e-12, "C=1 var≡0")

        return fn

    def batch_indep(c):
        def fn():
            t = make_tensors(c, 2, 7, 999)
            full = layer_norm(t["x"], t["w"], t["b"], 1e-6)
            for i in range(2):
                one = layer_norm(t["x"][i : i + 1], t["w"], t["b"], 1e-6)
                assert_rel(one, full[i : i + 1], 0.0, f"C={c} batch={i}")
            return "batch 维逐行独立"

        return fn

    for c in CS:
        run.case("4-degenerate", f"全零 w/b C={c}", zero_param(c))
        run.case("4-degenerate", f"单 token N=1 切片一致 C={c}", n1(c))
        run.case("4-degenerate", f"batch 独立性 C={c}", batch_indep(c))
    run.case("4-degenerate", "单元素归约维 C=1 → 输出恒等 bias", c1())


# ---------------------------------------------------------------- 组 5：residual_out 回写口径（设计稿附录 B.5）
def group_residual_out(run):
    # B.5 约定：C 沿用 768/1024/1152，N 沿用 1024/1025 双值；B 沿用 {1,2}
    cs, ns = (768, 1024, 1152), (1024, 1025)
    for c in cs:
        for b in BS:
            for n in ns:
                t = make_tensors(c, b, n, c * 13 + b * 7 + n)
                eps = 1e-6

                def fn_f64(t=t, eps=eps, tag=f"C={c} B={b} N={n} fp64"):
                    y, res = fused_add_layer_norm_residual(
                        t["x"], t["r"], t["w"], t["b"], eps
                    )
                    assert np.array_equal(res, t["x"] + t["r"]), (
                        f"{tag}: residual_out != x + r（逐位）"
                    )
                    assert_shapes(res, t["x"])
                    return "residual_out == x+r 逐位一致"

                run.case("5-residual", f"residual fp64 C={c} B={b} N={n}", fn_f64)

                def fn_y(t=t, eps=eps, tag=f"C={c} B={b} N={n} fp64"):
                    y, _ = fused_add_layer_norm_residual(
                        t["x"], t["r"], t["w"], t["b"], eps
                    )
                    ref = fused_add_layer_norm(t["x"], t["r"], t["w"], t["b"], eps)
                    assert np.array_equal(y, ref), (
                        f"{tag}: residual 变体与 fused 主输出不逐位一致（实现分叉）"
                    )
                    return "residual 变体 y 与 fused_add_layer_norm 逐位一致"

                run.case("5-residual", f"y 一致性 fp64 C={c} B={b} N={n}", fn_y)

                for dtype in DTYPES:
                    q = quantize(t, dtype)

                    def fn_res(
                        q=q, dtype=dtype, eps=eps, tag=f"C={c} B={b} N={n} {dtype}"
                    ):
                        y, res = fused_add_layer_norm_residual(
                            q["x"], q["r"], q["w"], q["b"], eps, dtype=dtype
                        )
                        # 期望口径 B.3.1：residual_out = cast(fp32(x) + fp32(r), dtype)
                        sum32 = np.asarray(q["x"], dtype=np.float32) + np.asarray(
                            q["r"], dtype=np.float32
                        )
                        expected = to_dtype(sum32, dtype)
                        assert np.array_equal(res, expected), (
                            f"{tag}: residual_out != cast(fp32(x)+fp32(r), {dtype})（逐位）"
                        )
                        assert_shapes(res, q["x"])
                        return (
                            f"residual_out == cast(fp32(x)+fp32(r), {dtype}) 逐位一致"
                        )

                    run.case(
                        "5-residual", f"residual {dtype} C={c} B={b} N={n}", fn_res
                    )

                    def fn_yrel(
                        q=q, dtype=dtype, eps=eps, tag=f"C={c} B={b} N={n} {dtype}"
                    ):
                        y, _ = fused_add_layer_norm_residual(
                            q["x"], q["r"], q["w"], q["b"], eps, dtype=dtype
                        )
                        ref = layer_norm(q["x"] + q["r"], q["w"], q["b"], eps)
                        assert_shapes(y, ref)
                        # B.3.2 统计基于回写后的 rounded 值，与逐位相加差一次 cast，落在 dtype 界内
                        return assert_rel(y, ref, DTYPE_TOL[dtype], tag)

                    run.case(
                        "5-residual", f"y vs ln(x+r) {dtype} C={c} B={b} N={n}", fn_yrel
                    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="N0 对拍自检（numpy, CPU）")
    ap.add_argument(
        "--selftest", action="store_true", help="运行全部自检用例（默认行为）"
    )
    ap.add_argument("--quiet", action="store_true", help="只打印汇总")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    run = Runner()
    groups = (
        ("1-dtype 误差界", group_dtype_bounds),
        ("2-边界用例", group_boundary),
        ("3-融合不变式", group_fused_invariant),
        ("4-退化与不变性", group_degenerate),
        ("5-residual 回写口径", group_residual_out),
    )
    for title, fn in groups:
        before = run.passed + run.failed
        fn(run)
        if not args.quiet:
            print(f"[{title}] +{run.passed + run.failed - before} 项")
    wall = time.perf_counter() - t0

    print(f"\n形状集合：C={CS} B={BS} N={NS} eps={EPSS} dtype={DTYPES}")
    print(
        f"容差：fp32≤{DTYPE_TOL['fp32']:.0e} bf16≤{DTYPE_TOL['bf16']:.0e} "
        f"fp16≤{DTYPE_TOL['fp16']:.0e}（按 max|ref| 归一）"
    )
    run.summary()
    print(f"总耗时（进程墙钟）：{wall:.2f} s —— 仅记录运行成本，非任何性能结论")
    return 0 if run.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
# 注：部分内容可能由AI生成
