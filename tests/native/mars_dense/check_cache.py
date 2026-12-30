"""Replay compact BF16 cache against independent FP32 attention on Mars."""

import ctypes as c
import torch
import sys

torch.manual_seed(235)
torch.cuda.set_stream(torch.cuda.Stream())
stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
run = c.CDLL(sys.argv[1] if len(sys.argv) > 1 else "./cache_probe.so").check


def args(*a):
    return (c.c_void_p * len(a))(*[t.data_ptr() for t in a])


def rand(*a):
    return torch.randn(*a, device="cuda").clamp(-6, 6).bfloat16()


def empty(n, dt=torch.int32):
    return torch.empty(n, device="cuda", dtype=dt)


def rotate(x, cs):
    a, b = x.float().chunk(2, -1)
    co, si = cs.float().chunk(2, -1)
    return torch.cat((a * co - b * si, b * co + a * si), -1).bfloat16()


def test(b, start, bias_on):
    cap = b * 32
    table = torch.randperm(cap, device="cuda", dtype=torch.int32).view(b, 32)
    row = torch.arange(b, device="cuda")
    lens = empty(b)
    lens.copy_(torch.tensor([start + i % 8 for i in range(b)]))
    cache = rand(2, cap, 8, 256, 128)
    cache.flatten()[::257] = 0
    ref = cache.clone()
    q, k, v = rand(b, 3, 8, 128).unbind(1)
    bias = rand(3, 8, 128)
    angle = rand(8192, 64).float()
    rope = torch.cat((angle.cos(), angle.sin()), -1).bfloat16()
    tags = empty(cap * 4096)
    out = rand(b, 8, 128)
    pos = empty(b, torch.int64)
    slots = empty(b, torch.int64)
    offsets = empty(b + 1).zero_()
    work = empty(16 * 1024 * 1024, torch.uint8)
    p = args(
        q, k, v, pos, rope, slots, lens, table, tags, out, cache, offsets, bias, work
    )

    def invoke(mode):
        assert run(mode, b, b, cap, int(bias_on), p, stream) == 0

    invoke(1)
    # Simulate a continuation with two new prompt tokens per row.
    lens.add_(2)
    offsets.copy_(torch.arange(b + 1, device="cuda") * 2)
    invoke(-1)
    for i in [2, 1]:
        x = lens.long() - i
        ind = (slice(None), table[row, x // 256].long(), slice(None), x % 256)
        cache[ind] = ref[ind]
    invoke(1)
    offsets.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        invoke(0)
    for step in range(6):
        pos.copy_(lens)
        slots.copy_(table[row, pos // 256].long() * 256 + pos % 256)
        lens.add_(1)
        raw = rand(3, b, 8, 128)
        for a, x in zip((q, k, v), raw):
            a.copy_(x)
        qr, kr, vr = raw + bias[:, None] if bias_on else raw
        cs = rope[pos, None]
        qr = rotate(qr, cs)
        ref[:, slots // 256, :, slots % 256] = torch.stack((rotate(kr, cs), vr), 1)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(q, qr), (q - qr).abs().max()
        diff = 0.0
        for i in range(b):
            n = int(lens[i])
            keys, values = (
                ref[:, table[i].long()]
                .transpose(1, 2)
                .reshape(2, 8, 8192, 128)[:, :, :n]
                .float()
            )
            scores = qr[i, :, None].float() @ keys.transpose(1, 2)
            expected = ((scores / 128**0.5).softmax(-1) @ values).squeeze(1)
            err = (expected - out[i].float()).abs().max().item()
            torch.testing.assert_close(out[i].float(), expected, atol=0.006, rtol=0.006)
            diff = max(err, diff)
        print("PASS", b, start, step, diff)
    invoke(-1)
    for i in range(b):
        n = int(lens[i])

        def valid(a):
            return (
                a[:, table[i].long()].transpose(1, 2).reshape(2, 8, 8192, 128)[:, :, :n]
            )

        assert torch.equal(valid(cache).view(torch.int16), valid(ref).view(torch.int16))
    print("EXACT", b, start, bias_on)


for case in [
    (1, 0, False),
    (1, 59, True),
    (4, 250, False),
    (16, 4088, True),
    (16, 8176, False),
]:
    test(*case)
