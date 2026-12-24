import argparse
import pathlib
import shutil

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

BM, BN, BK = 8, 16, 1


def arrangement(lhs, rhs, bias, out):
    # out: (B, P, N), strides (N*P, 1, P) -> outer (B, grid_p, grid_n), (BM, BN)
    out_t = out.tile((1, BM, BN))
    out_t.dtype = out_t.dtype.squeeze(0)

    # lhs: (B, P, K), strides (P*K, K, 1) -> outer (B, grid_p, grid_n),
    # inner (K,) of (BM, BK)
    lhs_t = lhs.tile((1, BM, BK)).tile((1, 1, -1)).expand((-1, -1, out_t.shape[2]))
    lhs_t.dtype = lhs_t.dtype.squeeze(0).squeeze(0)
    lhs_t.dtype.dtype = lhs_t.dtype.dtype.squeeze(0)

    # rhs: (1, K, N), strides (0, 1, K) -> outer (B, grid_p, grid_n),
    # inner (K,) of (BK, BN)
    rhs_t = (
        rhs.tile((1, BK, BN))
        .tile((1, -1, 1))
        .expand((out_t.shape[0], out_t.shape[1], -1))
    )
    rhs_t.dtype = rhs_t.dtype.squeeze(0).squeeze(1)
    rhs_t.dtype.dtype = rhs_t.dtype.dtype.squeeze(0)

    # bias: (1, 1, N), strides (0, 0, 1) -> outer (B, grid_p, grid_n), tile (1, BN)
    bias_t = bias.tile((1, 1, BN)).expand((out_t.shape[0], out_t.shape[1], -1))
    bias_t.dtype = bias_t.dtype.squeeze(0)
    return lhs_t, rhs_t, bias_t, out_t


def application(lhs, rhs, bias, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32) + ntl.cast(bias, ntl.float32)
    for k in range(lhs.shape[0]):
        acc += ntl.cast(lhs[k], ntl.float32) * ntl.cast(rhs[k], ntl.float32)
    out = ntl.cast(acc, out.dtype)  # noqa: F841


def premake(dtype):
    tensors = (
        Tensor(3, dtype=dtype),
        Tensor(3, dtype=dtype),
        Tensor(3, dtype=dtype),
        Tensor(3, dtype=dtype),
    )
    return arrangement, application, tensors


def run_tier1():
    import torch

    torch.manual_seed(0)
    B, C_in, H, W, C_out, kH, kW = 5, 3, 14, 14336, 1152, 14, 14
    Ho, Wo = H // kH, W // kW
    P, K = Ho * Wo, C_in * kH * kW

    for name, torch_dtype, nt_dtype in (
        ("bf16", torch.bfloat16, ninetoothed.bfloat16),
        ("fp16", torch.float16, ninetoothed.float16),
    ):
        x = torch.randn(B, C_in, H, W, device="cuda", dtype=torch_dtype)
        w = torch.randn(C_out, C_in, kH, kW, device="cuda", dtype=torch_dtype)
        # Distinct per-channel bias to catch any bias indexing bug immediately.
        b = torch.linspace(-2.0, 2.0, C_out, device="cuda", dtype=torch_dtype)

        ref = torch.nn.functional.conv2d(
            x.float(), w.float(), b.float(), stride=(kH, kW)
        ).to(torch_dtype)

        lhs = (
            x.view(B, C_in, Ho, kH, Wo, kW)
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .view(B, P, K)
        )
        rhs = torch.as_strided(w.view(C_out, K), (1, K, C_out), (0, 1, K))
        bias_3d = torch.as_strided(b, (1, 1, C_out), (0, 0, 1))
        out_4d = torch.empty(B, C_out, Ho, Wo, device="cuda", dtype=torch_dtype)
        out_3d = out_4d.view(B, C_out, P).transpose(1, 2)
        assert out_3d.stride() == (C_out * P, 1, P), (
            f"unexpected out stride: {out_3d.stride()}"
        )

        kernel = ninetoothed.make(arrangement, application, premake(nt_dtype)[2])
        kernel(lhs, rhs, bias_3d, out_3d)
        torch.cuda.synchronize()

        all_finite = torch.isfinite(out_4d).all().item()
        diff = (out_4d.float() - ref.float()).abs()
        exact = (
            (out_4d.view(torch.uint16) == ref.view(torch.uint16)).float().mean().item()
        )
        cos = torch.nn.functional.cosine_similarity(
            out_4d.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        rel_l2 = (diff.norm() / ref.float().norm()).item()
        passed = all_finite and cos > 0.9995 and rel_l2 < 5e-3
        print(
            f"[R14_TIER1:{name}] status={'PASS' if passed else 'FAIL'} "
            f"all_finite={all_finite} exact_match={exact * 100:.4f}% "
            f"max_abs={diff.max().item():.6f} cos={cos:.7f} rel_l2={rel_l2:.3e}"
        )


def build_aot(output_dir: pathlib.Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        ((), {"dtype": dtype}, {})
        for dtype in (ninetoothed.bfloat16, ninetoothed.float16)
    ]
    ninetoothed.build(
        premake,
        configs,
        caller="cuda",
        kernel_name="nt_gemm_conv2d_r14_verify",
        output_dir=output_dir,
        lazy=False,
    )
    raw_so = output_dir / "nt_gemm_conv2d_r14_verify.so"
    lib_so = output_dir / "libnt_gemm_conv2d_r14_verify.so"
    if not raw_so.is_file() or raw_so.stat().st_size == 0:
        raise RuntimeError(f"AOT build did not produce {raw_so}")
    if lib_so.is_symlink():
        lib_so.unlink()
    shutil.copy2(raw_so, lib_so)
    print("AOT_BUILD_OK", sorted(path.name for path in output_dir.iterdir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tier1", action="store_true", help="Run Tier-1 B=5 parity check"
    )
    parser.add_argument(
        "--build-aot", action="store_true", help="Build AOT C++/CUDA library"
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/work/aot/nt_conv2d_r14_verify"),
    )
    args = parser.parse_args()
    if args.tier1:
        run_tier1()
    if args.build_aot:
        build_aot(args.output_dir)
    if not args.tier1 and not args.build_aot:
        run_tier1()
