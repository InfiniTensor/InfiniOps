"""Build the SM80 RecurrentGatedDeltaRule single-token Triton variants."""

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
def state_slot(indices, batch, index_bytes):
    slot = batch
    if index_bytes == 8:
        slot = tl.load(indices.to(tl.pointer_type(tl.int64)) + batch)
    elif index_bytes == 4:
        slot = tl.load(indices.to(tl.pointer_type(tl.int32)) + batch).to(tl.int64)
    return slot


@triton.jit
def recurrent_delta(q, k, v, g, beta, pool, read_indices, write_indices, out,
                    final_state, heads, head_ratio, pool_rows, read_index_bytes,
                    write_index_bytes, normalize, D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    batch, head = row // (heads * D), (row // D) % heads
    read_slot = state_slot(read_indices, batch, read_index_bytes)
    write_slot = state_slot(write_indices, batch, write_index_bytes)
    # Invalid indices preserve both state and output. A separate destination
    # always uses the batch index and does not need to fit inside the pool.
    if (read_slot >= 0) & (read_slot < pool_rows) & (
            (write_index_bytes == 0) | ((write_slot >= 0) & (write_slot < pool_rows))):
        col = tl.arange(0, D)
        key_start = (batch * (heads // head_ratio) + head // head_ratio) * D
        query = tl.load(q + key_start + col).to(tl.float32)
        key = tl.load(k + key_start + col).to(tl.float32)
        if normalize:
            query = query * tl.rsqrt(tl.sum(query * query, 0) + 1e-6)
            key = key * tl.rsqrt(tl.sum(key * key, 0) + 1e-6)
        gate = batch * heads + head
        decay = tl.exp(tl.load(g + gate).to(tl.float32))
        coefficient = tl.load(beta + gate).to(tl.float32)
        state_row = ((read_slot * heads + head) * D + row % D) * D
        decayed = tl.load(pool + state_row + col).to(tl.float32) * decay
        value = tl.load(v + row).to(tl.float32)
        delta = coefficient * (value - tl.sum(decayed * key, 0))
        updated = decayed + delta * key
        y = tl.sum(updated * query, 0) * tl.rsqrt(tl.full((), D, tl.float32))
        tl.store(out + row, y)
        if write_index_bytes:
            target = ((write_slot * heads + head) * D + row % D) * D
            tl.store(pool + target + col, updated)
        else:
            tl.store(final_state + row * D + col, updated)


def build(output):
    if triton.__version__ != "3.4.0":
        raise ValueError("Use the package's pinned Triton 3.4.0 toolchain")
    target, warps = GPUTarget("cuda", 80, 32), 4
    expected = ["u64"] * 10 + ["u32", "u32", "u64", "u32", "u32", "u32", "u64"]
    output.mkdir(parents=True, exist_ok=True)
    declarations, variants, inventory = [], [], []
    for dim in (64, 128):
        for data in ("fp16", "bf16", "fp32"):
            for gate in ("fp16", "bf16", "fp32"):
                types = ([f"*{data}"] * 3 + [f"*{gate}"] * 2 + [f"*{data}"]
                         + ["*i8", "*i8", f"*{data}", f"*{data}"]
                         + ["i32", "i32", "i64", "i32", "i32", "i32", "constexpr"])
                signature = dict(zip(recurrent_delta.arg_names, types, strict=True))
                compiled = triton.compile(
                    ASTSource(fn=recurrent_delta, signature=signature, constexprs={"D": dim}),
                    target=target,
                    options={"num_warps": warps, "num_stages": 1, "enable_fp_fusion": False},
                )
                meta, code, ptx = compiled.metadata, compiled.asm["cubin"], compiled.asm["ptx"]
                prototype = re.search(r"\.entry\s+recurrent_delta\s*\((.*?)\)", ptx, re.S)
                if (prototype is None or re.findall(r"\.param\s+\.(\w+)", prototype[1]) != expected
                        or not re.search(r"\.target\s+sm_80\b", ptx) or not code.startswith(b"\x7fELF")
                        or meta.global_scratch_size or getattr(meta, "profile_scratch_size", 0)):
                    raise ValueError("Generated binary does not match the SM80 launcher ABI")
                symbol = f"delta_{dim}_{data}_{gate}"
                chunks = ["  " + ", ".join(f"0x{x:02x}" for x in code[i:i + 16]) + ","
                          for i in range(0, len(code), 16)]
                declarations.append(f"alignas(8) inline constexpr unsigned char {symbol}[] = {{\n"
                                    + "\n".join(chunks) + "\n};\n")
                variants.append(f"  {{{symbol}, {meta.shared}}},\n")
                inventory.append({"dimension": dim, "data": data, "gate": gate,
                                  "cubin_sha256": hashlib.sha256(code).hexdigest(),
                                  "bytes": len(code), "dynamic_shared_bytes": meta.shared})
    header = (
        "#pragma once\nnamespace external_triton_delta {\n"
        "struct Variant { const unsigned char *image; unsigned shared; };\n"
        "inline constexpr char entry[] = \"recurrent_delta\";\n"
        "inline constexpr int capability = 80;\n"
        f"inline constexpr unsigned threads = {warps * 32}, parameters = {len(expected)};\n"
        + "".join(declarations) + "inline constexpr Variant variants[] = {\n"
        + "".join(variants) + "};\n} // namespace external_triton_delta\n"
    )
    (output / "recurrent_delta_bundle.h").write_text(header, encoding="utf-8", newline="\n")
    (output / "recurrent_delta-build.json").write_text(json.dumps({
        "target": "sm_80", "triton": triton.__version__, "entry": "recurrent_delta",
        "parameter_types": expected, "variants": inventory,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    build(parser.parse_args().output)
