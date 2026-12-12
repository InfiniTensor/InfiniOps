import argparse
import pathlib
import shutil

import ninetoothed
from ninetoothed import Tensor

BLOCK_WO = 16
BLOCK_KW = 16


def arrangement(src, dst):
    # src / dst: 6D (B, Ho, Wo, C_in, kH, kW)
    # src strides: (s_b, kH * s_h, kW * s_w, s_c, s_h, s_w)
    # dst strides: (Ho * Wo * K, Wo * K, K, kH * kW, kW, 1)
    src_t = src.tile((1, 1, BLOCK_WO, 1, 1, BLOCK_KW))
    dst_t = dst.tile((1, 1, BLOCK_WO, 1, 1, BLOCK_KW))
    return src_t, dst_t


def application(src, dst):
    dst = src


def premake(dtype):
    tensors = (
        Tensor(6, dtype=dtype),
        Tensor(6, dtype=dtype),
    )
    return arrangement, application, tensors


def run_tier1():
    import torch

    torch.manual_seed(0)
    shapes = [
        (5, 3, 14, 14336, 14, 14),  # exact frozen sample.jpg patch_embed shape (Ho=1)
        (2, 3, 56, 112, 14, 14),    # general Ho>1 shape (Ho=4, Wo=8)
    ]
    for B, C_in, H, W, kH, kW in shapes:
        Ho, Wo = H // kH, W // kW
        K = C_in * kH * kW
        for name, torch_dtype, nt_dtype in (
            ("bf16", torch.bfloat16, ninetoothed.bfloat16),
            ("fp16", torch.float16, ninetoothed.float16),
        ):
            x = torch.randn(B, C_in, H, W, device="cuda", dtype=torch_dtype)
            ref = (
                x.view(B, C_in, Ho, kH, Wo, kW)
                .permute(0, 2, 4, 1, 3, 5)
                .contiguous()
            )
            s_b, s_c, s_h, s_w = x.stride()
            src_6d = torch.as_strided(
                x,
                (B, Ho, Wo, C_in, kH, kW),
                (s_b, kH * s_h, kW * s_w, s_c, s_h, s_w),
            )
            dst_6d = torch.empty((B, Ho, Wo, C_in, kH, kW), device="cuda", dtype=torch_dtype)

            kernel = ninetoothed.make(arrangement, application, premake(nt_dtype)[2])
            kernel(src_6d, dst_6d)
            torch.cuda.synchronize()

            diff_elems = (dst_6d.view(torch.uint16) != ref.view(torch.uint16)).sum().item()
            print(
                f"[R14_PACK_TIER1:{name}] shape={(B, C_in, H, W)} "
                f"status={'PASS' if diff_elems == 0 else 'FAIL'} "
                f"total={ref.numel()} diff_elems={diff_elems}"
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
        kernel_name="nt_pack_patch_embed_r14",
        output_dir=output_dir,
        lazy=False,
    )
    raw_so = output_dir / "nt_pack_patch_embed_r14.so"
    lib_so = output_dir / "libnt_pack_patch_embed_r14.so"
    if not raw_so.is_file() or raw_so.stat().st_size == 0:
        raise RuntimeError(f"AOT build did not produce {raw_so}")
    if lib_so.is_symlink():
        lib_so.unlink()
    shutil.copy2(raw_so, lib_so)
    print("AOT_BUILD_OK", sorted(path.name for path in output_dir.iterdir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier1", action="store_true")
    parser.add_argument("--build-aot", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/work/aot/nt_pack_patch_embed_r14"),
    )
    args = parser.parse_args()
    if args.tier1:
        run_tier1()
    if args.build_aot:
        build_aot(args.output_dir)
    if not args.tier1 and not args.build_aot:
        run_tier1()
