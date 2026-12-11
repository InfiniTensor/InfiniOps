"""Compile the RMS row kernel for SM80 and emit the native provider's bundle."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import triton
from triton import language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def rms_norm_row(x, weight, out, width, heads, x_row, x_head, y_row, y_head,
                 eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    outer, head = row // heads, row % heads
    column = tl.arange(0, BLOCK)
    valid = column < width
    values = tl.load(x + outer * x_row + head * x_head + column, valid, 0.0)
    squared_mean = tl.sum(values * values, axis=0) / width
    factor = tl.rsqrt(squared_mean + eps)
    scale = tl.load(weight + column, valid, 0.0)
    tl.store(out + outer * y_row + head * y_head + column, (values * factor) * scale, valid)


def build(output):
    if triton.__version__ != "3.4.0":
        raise ValueError("Use the package's pinned Triton 3.4.0 toolchain")
    block, warps, capability = 4096, 4, 80
    types = ("*fp32", "*fp32", "*fp32", "i32", "i32", "i64", "i64", "i64", "i64", "fp32",
             "constexpr")
    signature = dict(zip(rms_norm_row.arg_names, types, strict=True))
    compiled = triton.compile(
        ASTSource(fn=rms_norm_row, signature=signature, constexprs={"BLOCK": block}),
        target=GPUTarget("cuda", capability, 32),
        options={"num_warps": warps, "num_stages": 1, "enable_fp_fusion": False},
    )
    metadata, code, ptx = compiled.metadata, compiled.asm["cubin"], compiled.asm["ptx"]
    if metadata.global_scratch_size or getattr(metadata, "profile_scratch_size", 0):
        raise ValueError("This launcher expects a workspace-free kernel")
    prototype = re.search(r"\.entry\s+rms_norm_row\s*\((.*?)\)", ptx, flags=re.S)
    expected_params = ["u64"] * 3 + ["u32"] * 2 + ["u64"] * 4 + ["f32", "u64"]
    if (prototype is None or re.findall(r"\.param\s+\.(\w+)", prototype[1]) != expected_params
            or not re.search(r"\.target\s+sm_80\b", ptx) or not code.startswith(b"\x7fELF")):
        raise ValueError("Generated binary does not match the SM80 launcher ABI")
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(code).hexdigest()
    rows = ["  " + ", ".join(f"0x{x:02x}" for x in code[i:i + 16]) + ","
            for i in range(0, len(code), 16)]
    (output / "rms_norm_bundle.h").write_text(
        "#pragma once\nnamespace external_triton_rms {\n"
        f"inline constexpr unsigned kCapability = {capability};\n"
        f"inline constexpr unsigned kBlock = {block};\n"
        f"inline constexpr unsigned kThreads = {warps * 32};\n"
        f"inline constexpr unsigned kShared = {metadata.shared};\n"
        f"inline constexpr unsigned kParameters = {len(expected_params)};\n"
        'inline constexpr char kEntry[] = "rms_norm_row";\n'
        f'inline constexpr char kCubinSha256[] = "{digest}";\n'
        "alignas(8) inline constexpr unsigned char kCubin[] = {\n"
        + "\n".join(rows) + "\n};\n} // namespace external_triton_rms\n",
        encoding="utf-8", newline="\n",
    )
    (output / "rms_norm.cubin").write_bytes(code)
    (output / "rms_norm.ptx").write_text(ptx, encoding="utf-8", newline="\n")
    (output / "rms_norm-build.json").write_text(json.dumps({
        "target": "sm_80", "triton": triton.__version__, "entry": "rms_norm_row",
        "signature": signature, "parameter_types": expected_params, "decoded_global_scratch_bytes": 0,
        "threads": warps * 32, "block": block, "dynamic_shared_bytes": metadata.shared,
        "dsl_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cubin_sha256": digest, "cubin_bytes": len(code),
    }, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    build(parser.parse_args().output)
