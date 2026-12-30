import ctypes as c
import sys

import torch

torch.manual_seed(233)
torch.cuda.set_stream(torch.cuda.Stream())
stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
probe = c.CDLL(sys.argv[1])
run = probe.check


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


work = torch.empty(134217728, dtype=torch.uint8, device="cuda")
for n, k in ((3072, 8192), (8192, 1024), (7424, 8192), (8192, 3712)):
    w = (torch.randn(n, k, device="cuda") * 0.01).bfloat16()
    if k == 3712:
        w[:, 3696:] = 0
    if n == 7424:
        w[3696:3712] = 0
        w[-16:] = 0
    tiles = w.view(n // 16, 16, k // 32, 4, 8).permute(2, 0, 3, 1, 4).contiguous()

    compact = torch.empty(
        (*tiles.shape[:-1], 7), device=tiles.device, dtype=tiles.dtype
    )
    status = torch.empty(2, dtype=torch.int32, device=tiles.device)

    def pack(t):
        pointers = [c.c_void_p(v.data_ptr()) for v in (t, compact, status)]
        assert probe.pack(n, k, *pointers, stream) == 0
        return status.tolist()

    # Every vector spans too many exponents for the shared base.
    bad = torch.ones_like(tiles)
    bad[..., 0] = 0
    assert pack(bad)[0] > 0
    assert pack(tiles) == [0, 0]
    rng_state = torch.cuda.get_rng_state()
    for weight in (tiles, compact):
        torch.cuda.set_rng_state(rng_state)
        for m in [1, 3, 4, 8, 15, 16, 17, 128, 2048, 3840]:
            modes = [0]
            if m <= 16 and k == 8192:
                modes.append(1)
            if m <= 16 and k == 3712:
                modes.append(2)
            if m in (4, 16) and n == 7424 and weight.shape[-1] == 7:
                modes.append(3)
            if m in (4, 16) and k == 3712:
                modes.append(4)
            for mode in modes:
                x = rand(m, 2 * k if mode == 2 else k)
                y = rand(464, m, 8) if mode == 3 else rand(m, n)
                r = rand(m, k)
                a = rand(k)
                args = (c.c_void_p * 6)(
                    *[t.data_ptr() for t in (x, weight, y, r, a, work)]
                )

                def call():
                    assert run(m, n, k, mode, weight.shape[-1], args, stream) == 0

                call()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    call()
                for trial in range(2):
                    x.normal_()
                    r.normal_()
                    residual = x + r if mode in (1, 3) else r.clone()
                    if mode in (1, 3):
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
                        h = (
                            x.view(464, m, 8).transpose(0, 1).reshape(m, -1)
                            if mode == 4
                            else x
                        )
                    ref = h.float() @ w.float().t()
                    if mode == 3:
                        g, u = ref.bfloat16().float().chunk(2, 1)
                        ref = (
                            (torch.nn.functional.silu(g) * u)
                            .view(m, 464, 8)
                            .transpose(0, 1)
                        )
                    y.fill_(float("nan"))
                    graph.replay()
                    assert torch.equal(r, residual)
                    err = float((ref - y.float()).norm() / ref.norm())
                    assert err < 0.004, (
                        m,
                        n,
                        k,
                        mode,
                        trial,
                        err,
                    )
                    print("PASS", weight.shape[-1], m, n, k, mode, trial, round(err, 6))
