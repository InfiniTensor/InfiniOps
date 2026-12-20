"""Ascend W8A8 projection tests with a float32 reference."""

import moe_probe
import torch
import torch_npu  # noqa: F401


def check(slot, k, n):
    stream = torch.npu.current_stream()

    def call(name, *ts):
        moe_probe.invoke(name, slot, stream.npu_stream, *ts)

    x = torch.randn(32, k, dtype=torch.bfloat16).npu()
    a = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty(32, device="npu")
    w = torch.randint(-127, 128, (4, k, n), dtype=torch.int8).npu()
    ws = torch.full((4, n), 0.001, dtype=torch.bfloat16).npu()
    counts = torch.tensor([3, 0, 11, 18], device="npu")
    out = torch.empty(32, n, dtype=torch.bfloat16, device="npu")

    def project(weight):
        call("dynamic", x, a, s)
        call("gmm8", a, weight, ws, s, counts, out)

    def verify():
        v = a.cpu().float() * s.cpu()[:, None]
        torch.testing.assert_close(v, x.cpu().float(), rtol=0, atol=0.02)
        ref = torch.cat(
            [
                p @ mat.float() * scale.float()
                for p, mat, scale in zip(
                    v.split(counts.cpu().tolist()), w.cpu(), ws.cpu()
                )
            ]
        )
        torch.testing.assert_close(out.cpu().float(), ref, rtol=0.012, atol=0.02)

    try:
        call("dynamic", x, a, s[:-1])
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("invalid scale shape accepted")
    project(w)
    verify()
    nz = w.view(4, k // 16, 16, n // 32, 32).permute(0, 3, 1, 2, 4).contiguous()
    expected = nz
    nz = torch.empty_like(expected)
    call("pack8", w, nz)
    torch.testing.assert_close(nz.cpu(), expected.cpu(), rtol=0, atol=0)
    for bad in (torch.empty_like(w), nz[:, :-1].contiguous()):
        try:
            call("pack8", w, bad)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("invalid packed shape accepted")
    print("PASS packing", slot, k, n, flush=True)
    project(nz)
    verify()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        project(nz)
    x.neg_()
    graph.replay()
    verify()
    print("PASS grouped", slot, k, n, flush=True)
    wt = w[0].t().contiguous().t()
    call("gemm8", out, a, s[:, None], wt, ws[0].float()[:, None])
    ref = (a.cpu().float() @ wt.cpu().float()) * s.cpu()[:, None] * ws[0].cpu().float()
    torch.testing.assert_close(out.cpu().float(), ref, rtol=0.012, atol=0.02)
    print("PASS dense", slot, k, n, flush=True)


if __name__ == "__main__":
    torch.manual_seed(87)
    with torch.npu.stream(torch.npu.Stream()):
        for slot in (False, True):
            check(slot, 4096, 768)
            check(slot, 384, 4096)
