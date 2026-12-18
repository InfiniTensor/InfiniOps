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
