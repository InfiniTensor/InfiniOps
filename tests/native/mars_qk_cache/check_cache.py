"""Compare two Mars decode graphs with changing QKV inputs, positions and slots."""

import ctypes as c
import statistics
import sys

import torch

torch.manual_seed(235)
torch.cuda.set_stream(torch.cuda.Stream())
op = c.CDLL(sys.argv[1]).check
stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)


def test(n):
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    raw = rand(n, 1280)
    q, k, v = raw[:, :1024], raw[:, 1024:1152], raw[:, 1152:]
    qw, kw = rand(128), rand(128)
    pos = torch.randint(8192, (n,), device="cuda")
    cos, sin = rand(8192, 64), rand(8192, 64)
    slots = torch.randperm(8192, device="cuda")[:n]
    kc, vc = rand(8192, 128), rand(8192, 128)
    bufs = [q, k, v, qw, kw, pos, cos, sin, slots, kc, vc]
    ptr = (c.c_void_p * len(bufs))(*[t.data_ptr() for t in bufs])
    gs = []
    for mode in [0, 1]:
        assert op(mode, n, ptr, stream) == 0
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            assert op(mode, n, ptr, stream) == 0
        gs.append(g)
    for i in range(16):
        saved = [rand(*t.shape) for t in (raw, kc, vc)]
        slots.copy_(torch.randperm(8192, device="cuda")[:n])
        if i % 2:
            slots[::3].fill_(-1)
        pos.random_(0, 8192)
        for mode, g in enumerate(gs):
            for t, src in zip((raw, kc, vc), saved):
                t.copy_(src)
            g.replay()
            if mode == 0:
                ref = [t.clone() for t in (raw, kc, vc)]
            else:
                for t, r in zip((raw, kc, vc), ref):
                    assert torch.equal(t, r)
                assert torch.equal(v, saved[0][:, 1152:])
    times = []
    for mode in [0, 1]:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for _ in range(94):
                assert op(mode, n, ptr, stream) == 0
        g.replay()
        trial = []
        for _ in range(7):
            a, z = [torch.cuda.Event(enable_timing=True) for i in range(2)]
            a.record()
            for _ in range(10):
                g.replay()
            z.record()
            z.synchronize()
            trial.append(a.elapsed_time(z) * 1000 / 940)
        times.append(round(statistics.median(trial), 3))
    print(n, "exact", times, flush=True)


for n in [1, 3, 4, 7, 8, 15, 16, 32]:
    test(n)
print("PASS")
