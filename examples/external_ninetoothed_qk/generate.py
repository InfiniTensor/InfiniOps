"""Lower the upstream Q/K RMS operation for a caller-supplied width set.

Adapted from InfiniTensor/InfiniOps 4d32ac4 src/ninetoothed/ops/fused_qk_norm.
Independent Q and K images retain head and token strides, with no model profile.
"""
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
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def norm(x, w, eps, head_dim, y):
    value = nl.cast(x, nl.float32)
    scale = nl.rsqrt(nl.sum(value * value) / head_dim + eps)
    y = nl.cast(value * scale * nl.cast(w, nl.float32), y.dtype)


def lower(target, width, fp16, warps):
    dtype = nt.float16 if fp16 else nt.bfloat16

    def tile(name):
        tensor = nt.Tensor(shape=(None, None, width), other=0, dtype=dtype, name=name)
        return tensor.tile((1, 1, triton.next_power_of_2(width)))

    norm.__annotations__ = dict(x=tile("x"), w=tile("w"),
                                eps=nt.Tensor(0, dtype=nt.float32, name="eps"),
                                head_dim=nt.Tensor(0, dtype=nt.float32, name="head_dim"), y=tile("y"))
    fn = runpy.run_path(CodeGenerator()(norm, "cuda", "nine_qk", warps, 1, None, False))["nine_qk"]
    fields = ["pointer", "size_0", "size_1", "stride_0", "stride_1", "stride_2"]
    names = ["ninetoothed_" + x + "_" + field for x in "wxy" for field in fields]
    if fn.arg_names != ["eps", "head_dim"] + names:
        raise ValueError("NineToothed argument order changed: " + str(fn.arg_names))
    ptr = "*fp16" if fp16 else "*bf16"
    column = [ptr, "i64", "i64", "constexpr", "constexpr", "constexpr"]
    matrix = [ptr, "i64", "i64", "i64", "i64", "constexpr"]
    signature = dict(zip(fn.arg_names, ["fp32", "fp32"] + column + matrix * 2, strict=True))
    constants = {k: int(k.endswith("_2")) for k, v in signature.items() if v == "constexpr"}
    image = triton.compile(ASTSource(fn, signature=signature, constexprs=constants),
                           target=target, options={"num_warps": warps, "num_stages": 1,
                                                   "enable_fp_fusion": False})
    ptx, meta, code = image.asm["ptx"], image.metadata, image.asm["cubin"]
    args = re.search(r"\.entry\s+nine_qk\s*\((.*?)\)", ptx, re.S)
    if (not args or re.findall(r"\.param\s+\.(\w+)", args[1]) != ["f32"] * 2 + ["u64"] * 14
            or meta.global_scratch_size or getattr(meta, "profile_scratch_size", 0)
            or not code.startswith(b"\x7fELF") or f".target sm_{target.arch}" not in ptx):
        raise ValueError("incompatible QK image")
    return code, meta.shared


def build(output, arch, widths):
    if importlib.metadata.version("ninetoothed") != "0.26.0" or triton.__version__ != "3.4.0":
        raise ValueError("requires ninetoothed 0.26.0 and triton 3.4.0")
    output.mkdir(parents=True, exist_ok=True)
    target = GPUTarget("cuda", arch, 32)
    warps = 4
    lines = ["#pragma once", "namespace nine_qk {",
             "struct Image { unsigned width, threads, shared, capability; bool fp16; const unsigned char *code; };"]
    images, manifest = [], []
    for width in sorted(set(widths)):
        if width <= 0:
            raise ValueError("head widths must be positive")
        for fp16 in (True, False):
            code, shared = lower(target, width, fp16, warps)
            name = f"row_{width}_{int(fp16)}"
            lines.append(f"alignas(8) inline constexpr unsigned char {name}[] = {{")
            for i in range(0, len(code), 24):
                lines.append(",".join(map(str, code[i:i + 24])) + ",")
            lines.append("};")
            images.append(f"{{{width},{warps * target.warp_size},{shared},{arch},{int(fp16)},{name}}},")
            manifest.append(dict(width=width, arch=arch, fp16=fp16, warps=warps, shared=shared,
                                 sha256=hashlib.sha256(code).hexdigest()))
    lines += ["inline constexpr Image images[] = {", *images, "};", "}"]
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "qk_images.h").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("arch", type=int)
    parser.add_argument("widths", nargs="+", type=int)
    args = parser.parse_args()
    build(args.output, args.arch, args.widths)
