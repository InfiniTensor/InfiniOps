import ctypes as c
import sys
from itertools import product

import torch

torch.manual_seed(13)
torch.cuda.set_stream(torch.cuda.Stream())
stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
run = c.CDLL(sys.argv[1]).check


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


for n, hnd in product((1, 4, 16, 73), (0, 1)):
    q, k, v = [rand(n, 8, 128) for _ in range(3)]
    b = rand(3, 8, 128)
    pos = torch.randperm(256, device="cuda")[:n]
    cs = rand(256, 128)
    sl = torch.randperm(512, device="cuda")[:n]
    if n > 1:
        sl[1] = -1
    kc, vc = [rand(2, 256, 8, 128) for _ in range(2)]
    if hnd:
        kc, vc = [z.transpose(1, 2).contiguous().transpose(1, 2) for z in (kc, vc)]
    x = rand(n, 8192)
    a = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty((n, 1), device="cuda")
    y = rand(n, 3072)
    w = torch.randint(-127, 128, (3072, 8192), device="cuda", dtype=torch.int8)
    t = torch.rand((3072, 1), device="cuda") * 0.01
    args = (c.c_void_p * 15)(
        *[z.data_ptr() for z in (q, k, v, b, pos, cs, sl, kc, vc, x, a, s, y, w, t)]
    )

    def call():
        assert run(n, args, stream, hnd) == 0

    call()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        call()
    for repeat in range(2):
        q.normal_()
        x.normal_()
        k.normal_()
        v.normal_()
        if repeat:
            x[0] = 0

        def rot(z):
            left, right = z.float().chunk(2, -1)
            co, si = cs[pos].float().unsqueeze(1).chunk(2, -1)
            return torch.cat(
                [left * co - right * si, right * co + left * si], -1
            ).bfloat16()

        ref = rot(q + b[0])
        kr, vr = kc.clone(), vc.clone()
        mask = sl >= 0
        kr[sl[mask] // 256, sl[mask] % 256] = rot(k + b[1])[mask]
        vr[sl[mask] // 256, sl[mask] % 256] = (v + b[2])[mask]
        scale = x.float().abs().amax(1, keepdim=True).clamp_min(1.0e-12) / 127
        qa = (
            (
                x.cpu().double()
                * 127
                / x.cpu().double().abs().amax(1, keepdim=True).clamp_min(1.0e-12)
            )
            .cuda()
            .round()
            .clamp(-127, 127)
            .to(torch.int8)
        )
        g.replay()
        torch.cuda.synchronize()
        for key, z, r in [("q", q, ref), ("kc", kc, kr), ("vc", vc, vr), ("i8", a, qa)]:
            assert torch.equal(z, r), (
                key,
                n,
                (z != r).sum().item(),
                (z.float() - r.float()).abs().max().item(),
            )
        torch.testing.assert_close(s, scale, rtol=2e-7, atol=0)
        yf = (qa.float() @ w.float().t()) * scale * t.t() + b.view(-1).float()
        err = float((y.float() - yf).norm() / yf.norm())
        assert err < 0.003, err
        print("hnd", hnd, "PASS", n, repeat, "rel_error", err)
