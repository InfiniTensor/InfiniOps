"""Run against the installed Ascend library and the adjacent moe_probe.cc."""

import moe_probe
import torch
import torch_npu

B = torch.bfloat16
INT32 = torch.int32
F = torch.float32


def rand(*shape):
    return torch.randn(*shape).to(B)


def split():
    x, cache = rand(4, 1280), rand(8192, 128)
    pos = torch.tensor([0, 127, 128, 8191])
    wq, wk = rand(128), rand(128)
    cos, sin = cache[pos].float().chunk(2, -1)

    def ref(x, w):
        y = x.float().reshape(4, -1, 128)
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * w).to(B)
        a, b = y.float().chunk(2, -1)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        return torch.cat([a * c - b * s, a * s + b * c], -1).flatten(1).to(B)

    q, k, v = x.split((1024, 128, 128), -1)
    return [x, cache, pos, wq, wk], [ref(q, wq), ref(k, wk), v.contiguous()]


def gate():
    x = torch.randperm(128).repeat(16, 1).to(B) / 16
    vals, ids = x.float().topk(8)
    return [x], [vals.softmax(1).to(B), ids.int(), torch.empty_like(x, dtype=F)]


def permute():
    x = rand(16, 128)
    ids = torch.randperm(128, dtype=INT32).reshape(16, 8)
    _, mapping = torch_npu.npu_moe_token_permute(x.npu(), ids.npu())
    order = ids.flatten().argsort()
    return [x, ids], [x[order // 8], mapping.cpu()]


def unpermute():
    x, order, probs = rand(128, 128), torch.randperm(128, dtype=INT32), rand(16, 8)
    out = torch_npu.npu_moe_token_unpermute(x.npu(), order.npu(), probs=probs.npu())
    return [x, order, probs], [out.cpu()]


def init():
    ids = torch.randperm(128, dtype=INT32).reshape(16, 8)
    x = rand(16, 128)
    data = torch.empty(128, 128, dtype=B)
    data[:64] = x[ids.flatten().argsort()[:64] // 8]
    indices = ids.flatten().clone()
    indices[indices >= 64] = -1
    return [x, ids], [
        data,
        indices,
        torch.ones(64, dtype=torch.int64),
        torch.empty(128),
    ]


def finalize():
    x, score = rand(128, 128), torch.rand(16, 8)
    ids = torch.randperm(128, dtype=INT32)
    ids[ids >= 64] = -1
    y = x[ids.clamp_min(0)].float() * (ids[:, None] >= 0)
    return [x, score, ids], [(y.view(16, 8, 128) * score[..., None]).sum(1).to(B)]


def gmm():
    x, w = rand(16, 128), rand(3, 128, 128)
    counts = torch.tensor([4, 0, 12])
    y = torch.cat([x[:4].float() @ w[0].float(), x[4:].float() @ w[2].float()])
    return [x, w, counts], [y.to(B)]


def attention():
    q, k, v = rand(2, 8, 1, 128), rand(2, 1, 128, 128), rand(2, 1, 128, 128)
    mask = (torch.arange(128) >= torch.tensor([17, 127])[:, None])[:, None, None]
    table = torch.tensor([[1], [0]], dtype=INT32)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.flip(0).float(), v.flip(0).float(), attn_mask=~mask
    )
    return [q, k, v, mask, table], [out.to(B)]


def check(case, slot):
    name = case.__name__
    inputs, expected = case()
    xs = [t.contiguous().npu() for t in inputs]
    ys = [torch.empty_like(t.contiguous(), device="npu") for t in expected]
    stream = torch.npu.current_stream().npu_stream

    def call(*args):
        moe_probe.invoke(name, slot, stream, *args)

    try:
        call(xs[0].float(), *xs[1:], *ys)
    except (ValueError, RuntimeError) as exc:
        if "cast Python" in str(exc):
            raise
        pass
    else:
        raise AssertionError("accepted invalid dtype")
    call(*xs, *ys)
    torch.npu.synchronize()
    if name == "split":
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            call(*xs, *ys)
        for y in ys:
            y.zero_()
        graph.replay()
    for i, (actual, ref) in enumerate(zip(ys, expected)):
        if (name, i) in {("gate", 2), ("init", 3)}:
            continue  # Disabled auxiliary outputs have unspecified contents.
        if (name, i) == ("init", 0):
            actual, ref = actual[:64], ref[:64]
        torch.testing.assert_close(actual.cpu(), ref, atol=0.02, rtol=0.02)
    print("PASS", name, "slot 0" if slot else "default", flush=True)


def check_packed_experts(k, n, slot):
    stream = torch.npu.current_stream()

    def call(name, *args):
        moe_probe.invoke(name, slot, stream.npu_stream, *args)

    w = rand(4, n, k)
    weight = w.npu()
    ref = w.view(4, n // 16, 16, k // 16, 16).permute(0, 3, 1, 2, 4)
    packed = torch.empty(ref.shape, dtype=B, device="npu")
    call("pack_bf16", weight, packed)
    torch.testing.assert_close(packed.cpu(), ref, atol=0, rtol=0)
    try:
        call("pack_bf16", weight, packed[:, :-1].contiguous())
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("invalid BF16 packing shape accepted")

    x = rand(32, k).npu()
    y = torch.empty(32, n, dtype=B, device="npu")
    counts = torch.tensor([1, 0, 16, 15]).npu()
    call("gmm_bf16", x, packed, counts, y)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        call("gmm_bf16", x, packed, counts, y)
    for sizes in ([1, 0, 16, 15], [7, 8, 0, 17]):
        x.normal_()
        counts.copy_(torch.tensor(sizes))
        y.zero_()
        graph.replay()
        parts = x.cpu().float().split(sizes)
        expected = torch.cat([a @ b.T for a, b in zip(parts, w.float())])
        torch.testing.assert_close(y.cpu(), expected.to(B), atol=0.02, rtol=0.02)
    print("PASS packed experts", k, n, slot, flush=True)


def check_paged_replay(batch, blocks, slot):
    """A captured decoder must read new lengths, page mappings and queries."""
    pages = batch * blocks
    length = blocks * 128
    q = rand(batch, 8, 1, 128)
    k, v = rand(pages, 1, 128, 128), rand(pages, 1, 128, 128)
    table = torch.randperm(pages, dtype=INT32).view(batch, blocks)
    lengths = torch.linspace(1, length, batch).long()
    mask = (torch.arange(length) >= lengths[:, None])[:, None, None]
    inputs = [x.contiguous().npu() for x in (q, k, v, mask, table)]
    out = torch.empty_like(inputs[0])
    stream = torch.npu.current_stream()

    def run():
        moe_probe.invoke("attention", slot, stream.npu_stream, *inputs, out)

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        run()
    for changed in (False, True):
        if changed:
            q.normal_()
            mask, table = mask.flip(0), table.flip(1)
            inputs[0].copy_(q)
            inputs[3].copy_(mask)
            inputs[4].copy_(table)
        out.zero_()
        graph.replay()
        keys, values = [
            bank[table.long()].reshape(batch, 1, length, 128).float()
            for bank in (k, v)
        ]
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), keys, values, attn_mask=~mask
        )
        torch.testing.assert_close(out.cpu(), expected.to(B), atol=0.02, rtol=0.02)
    print("PASS paged replay", batch, blocks, slot, flush=True)


if __name__ == "__main__":
    torch.manual_seed(87)
    for explicit in (False, True):
        with torch.npu.stream(torch.npu.Stream()):
            for test in (
                split,
                gate,
                permute,
                unpermute,
                init,
                finalize,
                gmm,
                attention,
            ):
                check(test, explicit)
            for batch, blocks in ((16, 64), (8, 17), (16, 16), (4, 64)):
                check_paged_replay(batch, blocks, explicit)
            for k, n in ((2048, 768), (384, 2048)):
                check_packed_experts(k, n, explicit)
