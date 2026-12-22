"""Lower a row template once per requested width. No Python needed at inference."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import runpy

import ninetoothed as nt
import ninetoothed.language as nl
from ninetoothed.generation import CodeGenerator
import triton
from triton.compiler import ASTSource


def norm(x, w, eps, y):
    total = nl.sum(x * x)
    y = x * nl.rsqrt(total / x.shape[-1] + eps) * w


def residual_norm(x, w, eps, y):
    value = x + y
    total = nl.sum(value * value)
    y = value
    x = value * nl.rsqrt(total / x.shape[-1] + eps) * w


def lower(kernel, entry, width, target, warps):
    x = nt.Tensor(shape=(None, width), dtype=nt.float32, name="x")
    # Model the shared vector as a view with row stride zero. Expanding
    # both axes can also broadcast the columns on NineToothed 0.26.
    w = nt.Tensor(shape=(None, width), dtype=nt.float32, name="w")
    eps = nt.Tensor(0, dtype=nt.float32, name="eps")
    y = nt.Tensor(shape=(None, width), dtype=nt.float32, name="y")
    tile = (1, width)
    kernel.__annotations__ = dict(x=x.tile(tile), w=w.tile(tile),
                                eps=eps, y=y.tile(tile))
    path = CodeGenerator()(kernel, "cuda", entry, warps, 1, None, False)
    fn = runpy.run_path(path)[entry]
    names = ["w_pointer", "w_size_0", "w_stride_0", "w_stride_1",
             "x_pointer", "x_size_0", "x_stride_0",
             "x_stride_1", "y_pointer", "y_size_0", "y_stride_0", "y_stride_1"]
    if fn.arg_names != ["eps"] + ["ninetoothed_" + s for s in names]:
        raise ValueError("NineToothed parameter order changed")
    matrix = ["*fp32", "i64", "i64", "constexpr"]
    signature = dict(zip(fn.arg_names, ["fp32", "*fp32", "i64", "constexpr", "constexpr"]
                         + matrix * 2, strict=True))
    unit = {k: 1 for k, v in signature.items() if v == "constexpr"}
    unit["ninetoothed_w_stride_0"] = 0
    result = triton.compile(ASTSource(fn, signature=signature, constexprs=unit),
                            target=target, options={"num_warps": warps, "num_stages": 1,
                                                    "enable_fp_fusion": False})
    ptx, meta, code = result.asm["ptx"], result.metadata, result.asm["cubin"]
    match = re.search(rf"\.entry\s+{entry}\s*\((.*?)\)", ptx, re.S)
    if (not match or re.findall(r"\.param\s+\.(\w+)", match[1]) != ["f32"] + ["u64"] * 9
            or meta.global_scratch_size or getattr(meta, "profile_scratch_size", 0)
            or not code.startswith(b"\x7fELF") or f".target sm_{target.arch}" not in ptx):
        raise ValueError("incompatible NineToothed image")
    return code, meta.shared


def build(output, widths, residual, arch):
    if importlib.metadata.version("ninetoothed") != "0.26.0" or triton.__version__ != "3.4.0":
        raise ValueError("requires ninetoothed 0.26.0 and triton 3.4.0")
    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "cuda" or target.arch != arch:
        raise ValueError("build worker differs from the requested CUDA target")
    output.mkdir(parents=True, exist_ok=True)
    warps = 4
    lines = ["#pragma once", "namespace nine {",
             "struct Image { unsigned width, threads, shared, capability; const unsigned char *code; };"]
    images, manifest = [], []
    widths = sorted(set(widths))
    entries = [(norm, "nine_row")]
    if residual:
        entries.append((residual_norm, "nine_residual"))
    for kernel, entry in entries:
        for width in widths:
            if width <= 0 or width & (width - 1):
                raise ValueError("a whole-row tile needs a power-of-two width")
            code, shared = lower(kernel, entry, width, target, warps)
            lines.append(f"alignas(8) inline constexpr unsigned char {entry}_{width}[] = {{")
            for i in range(0, len(code), 24):
                lines.append(",".join(map(str, code[i:i + 24])) + ",")
            lines.append("};")
            images.append(f"{{{width},{warps * target.warp_size},{shared},{target.arch},{entry}_{width}}},")
            manifest.append(dict(entry=entry, width=width, arch=target.arch, shared=shared, warps=warps,
                                 sha256=hashlib.sha256(code).hexdigest()))
        lines += [f"inline constexpr Image {entry}[] = {{", *images, "};"]
        images.clear()
    lines.append("}")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "nine_bundle.h").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("widths", nargs="+", type=int)
    parser.add_argument("--arch", required=True, type=int)
    parser.add_argument("--residual", action="store_true")
    args = parser.parse_args()
    build(args.output, args.widths, args.residual, args.arch)
