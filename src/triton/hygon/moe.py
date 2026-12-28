"""Build-time BF16 grouped GEMM. Shipping the HSACO avoids a serving-time JIT."""

import sys
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget


@triton.jit
def routed_gemm(
    x,
    w,
    out,
    routes,
    experts,
    count,
    pairs,
    ne,
    divisor,
    n,
    k,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Each aligned row tile belongs to exactly one local expert. The row
    # permutation indexes token/top-k pairs, not rows of the packed workspace.
    block = tl.program_id(1)
    if block * BM >= tl.load(count):
        return
    expert = tl.load(experts + block)
    if expert < 0 or expert >= ne:
        return
    rows = tl.load(routes + block * BM + tl.arange(0, BM))
    valid = (rows >= 0) & (rows < pairs)
    rows = tl.where(valid, rows, 0)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    a = x + (rows // divisor)[:, None] * k + inner[None, :]
    b = w + expert.to(tl.int64) * n * k + cols[None, :] * k + inner[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(k // BK):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += BK
        b += BK
    tl.store(out + rows[:, None] * n + cols[None, :], acc, mask=valid[:, None])


def build(arch, path):
    target = GPUTarget("hip", arch, 64)
    types = ["*bf16"] * 3 + ["*i32"] * 3 + ["i32"] * 5 + ["constexpr"] * 3
    code = []
    for m in (16, 32, 64):
        src = triton.compiler.ASTSource(
            fn=routed_gemm,
            signature=dict(zip(routed_gemm.arg_names, types, strict=True)),
            constexprs={(11,): m, (12,): 64, (13,): 32},
            attrs={(i,): [["tt.divisibility", 16]] for i in (9, 10)},
        )
        kernel = triton.compile(src, target=target, options={"num_warps": 4})
        meta = kernel.metadata
        if any(getattr(meta, f"{x}_scratch_size", 0) for x in ("global", "profile")):
            raise RuntimeError("HCU routed GEMM requires unsupported scratch memory")
        data = kernel.asm["hsaco"]
        code.append(f"alignas(64) static const unsigned char image{m}[] = {{")
        for i in range(0, len(data), 32):
            code.append(",".join(map(str, data[i : i + 32])) + ",")
        code.append("};")
        code.append(
            f'constexpr Kernel k{m}{{image{m}, "{kernel.name}", '
            f"{meta.num_warps * target.warp_size}, {meta.shared}}};"
        )
    Path(path).write_text("\n".join(code) + "\n")


if __name__ == "__main__":
    build(*sys.argv[1:])
