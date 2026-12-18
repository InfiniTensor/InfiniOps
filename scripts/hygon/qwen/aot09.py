from q9_experts import moe9_gate, moe9_down
from kernels09 import split_q9, merge_q9
import sys
import torch
from pathlib import Path

out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
with (out / "q9_images.h").open("w") as h:
    for i, dt in enumerate([torch.float16, torch.bfloat16]):

        def a(dtype):
            return torch.zeros(16, device="cuda", dtype=dtype)

        q, k, v, y = [a(dt) for _ in range(4)]
        ls, tab = a(torch.int32), a(torch.int32)
        tmp, ms = a(torch.float32), a(torch.float32)
        kern = [
            split_q9.warmup(
                q,
                k,
                v,
                ls,
                tab,
                tmp,
                ms,
                17,
                3,
                6,
                128**-0.5,
                1024,
                64,
                256,
                grid=(6, 1),
                num_warps=1,
            ),
            merge_q9.warmup(
                tmp, ms, ls, y, 6, 64, 128, 32, grid=(8, 1, 4), num_warps=1
            ),
        ]
        for j, c in enumerate(kern):
            print(
                c.metadata.name,
                c.metadata.shared,
                c.metadata.num_warps,
                c.metadata.target,
                c.asm.keys(),
            )
            blob = c.asm["hsaco"]
            name = f"q9_image_{i * 2 + j}"
            h.write(
                f"alignas(16) static const unsigned char {name}[]={{"
                + ",".join(map(str, blob))
                + "};\n"
            )
            h.write(f"static constexpr int {name}_shared={c.metadata.shared};\n")
            (out / (name + ".ttir")).write_text(c.asm["ttir"])


def export_moe(out):
    # Group a tile of 16 routed rows. The decode and prefill tunings share the same data layout.
    with (out / "experts09_images.h").open("w") as h:
        for dt in [torch.float16, torch.bfloat16]:

            def z(tp):
                return torch.empty(16, device="cuda", dtype=tp)

            x, w, a, o = [z(dt) for _ in range(4)]
            idx, ex, tot = [z(torch.int32) for _ in range(3)]
            p = z(torch.float32)
            for j, (bn, bk, nw, dn, dw) in enumerate(
                [(16, 128, 1, 64, 2), (32, 128, 2, 64, 1)]
            ):
                gate = moe9_gate.warmup(
                    x,
                    w,
                    idx,
                    ex,
                    tot,
                    a,
                    128,
                    bn,
                    bk,
                    grid=(192 // bn, 64),
                    num_warps=nw,
                    num_stages=1,
                )
                down = moe9_down.warmup(
                    a,
                    w,
                    idx,
                    ex,
                    tot,
                    p,
                    o,
                    128,
                    dn,
                    grid=(4096 // dn, 64),
                    num_warps=dw,
                    num_stages=1,
                )
                for i, c in enumerate([gate, down]):
                    n = (4 if dt == torch.bfloat16 else 0) + 2 * j + i
                    name = f"proj9_{n}"
                    print(
                        name,
                        c.metadata.name,
                        c.metadata.shared,
                        c.metadata.num_warps,
                        c.metadata.target,
                    )
                    blob = c.asm["hsaco"]
                    h.write(
                        f"alignas(16) static const unsigned char {name}[]={{"
                        + ",".join(map(str, blob))
                        + "};\n"
                    )
                    h.write(
                        f"static constexpr int {name}_sm={c.metadata.shared},{name}_nx={4096 // dn if i else 192 // bn},{name}_nt={64 * c.metadata.num_warps};\n"
                    )
                    (out / (name + ".ttir")).write_text(c.asm["ttir"])


export_moe(out)


def emit_split(out):
    from q9_experts import moe9_partial, moe9_silu

    with (out / "split09_images.h").open("w") as f:
        for dt in [torch.float16, torch.bfloat16]:

            def buf(t):
                return torch.empty(32, dtype=t, device="cuda")

            x, w, a, p = buf(dt), buf(dt), buf(dt), buf(torch.float32)
            idx, e, total = [buf(torch.int32) for _ in range(3)]
            for j, (bn, bk, s, nw) in enumerate([(16, 128, 2, 1), (16, 128, 2, 1)]):
                up = moe9_partial.warmup(
                    x,
                    w,
                    idx,
                    e,
                    total,
                    p,
                    32,
                    bn,
                    bk,
                    s,
                    grid=(192 // bn, 32, s),
                    num_warps=nw,
                    num_stages=1,
                )
                act = moe9_silu.warmup(p, a, s, grid=(96,), num_warps=1, num_stages=1)
                for i, c in enumerate([up, act]):
                    name = "spl9_" + str((4 if dt == torch.bfloat16 else 0) + 2 * j + i)
                    blob = c.asm["hsaco"]
                    f.write(
                        f"alignas(16) static const unsigned char {name}[]={{"
                        + ",".join(map(str, blob))
                        + "};\n"
                    )
                    f.write(
                        f"static constexpr int {name}_sm={c.metadata.shared},{name}_nx={192 // bn},{name}_nz={s},{name}_nt={64 * c.metadata.num_warps};\n"
                    )
                    print(
                        name,
                        c.metadata.name,
                        c.metadata.shared,
                        c.metadata.num_warps,
                        c.metadata.target,
                    )
                    (out / (name + ".ttir")).write_text(c.asm["ttir"])


emit_split(out)
