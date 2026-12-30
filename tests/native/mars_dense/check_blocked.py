import ctypes as c
import sys

import torch

torch.manual_seed(233)
torch.cuda.set_stream(torch.cuda.Stream())
stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
run = c.CDLL(sys.argv[1]).check


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


work = torch.empty(134217728, dtype=torch.uint8, device="cuda")
for n, k in ((3072, 8192), (8192, 1024), (7424, 8192), (8192, 3712)):
    w = rand(n, k)
    weight = w.view(n // 16, 16, k // 32, 4, 8).permute(2, 0, 3, 1, 4).contiguous()
    for m in [1, 3, 4, 8, 15, 16, 17, 128, 2048, 3840]:
        modes = [0]
        if m <= 16 and k == 8192:
            modes.append(1)
        if m <= 16 and k == 3712:
            modes.append(2)
        for mode in modes:
            x = rand(m, 2 * k if mode == 2 else k)
            y = rand(m, n)
            r = rand(m, k)
            a = rand(k)
            args = (c.c_void_p * 6)(*[t.data_ptr() for t in (x, weight, y, r, a, work)])

            def call():
                assert run(m, n, k, mode, args, stream) == 0

            call()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                call()
            for trial in range(2):
                x.normal_()
                r.normal_()
                residual = x + r if mode == 1 else r.clone()
                if mode == 1:
                    ref = residual.float()
                    h = (
                        ref
                        * torch.rsqrt(ref.square().mean(1, keepdim=True) + 1e-6)
                        * a.float()
                    ).bfloat16()
                elif mode == 2:
                    g, u = x.float().chunk(2, -1)
                    h = (torch.nn.functional.silu(g) * u).bfloat16()
                else:
                    h = x
                ref = h.float() @ w.float().t()
                y.fill_(float("nan"))
                graph.replay()
                assert torch.equal(r, residual)
                err = float((ref - y.float()).norm() / ref.norm())
                assert err < 0.004, (m, n, k, mode, trial, err)
                print("PASS", m, n, k, mode, trial, round(err, 6))
