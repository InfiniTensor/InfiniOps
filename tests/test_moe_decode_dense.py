import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "MoeDecodeDense"):
    pytest.skip(
        "`MoeDecodeDense` is not available on this platform", allow_module_level=True
    )


@pytest.mark.parametrize(
    "h,i,topk",
    [(256, 256, 2), (256, 512, 2), (2048, 256, 9), (128, 256, 2), (256, 128, 2)],
)
@pytest.mark.parametrize("offset", [0, 1])
def test_moe_decode_dense(h, i, topk, device, implementation_index, offset):
    x, w13, w2 = (
        (torch.randn(2, h, device=device) * 0.2).bfloat16(),
        (torch.randn(topk, 2 * i, h, device=device) * 0.2).bfloat16(),
        (torch.randn(topk, h, i, device=device) * 0.2).bfloat16(),
    )
    w = torch.tensor([[0.3, 0.7], [0.8, 0.2]], dtype=torch.float32, device=device)
    idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
    if topk == 9:
        routes = torch.arange(topk, dtype=torch.int32, device=device)
        idx = torch.stack((routes, routes.flip(0)))
        w = torch.softmax(torch.randn(2, topk, device=device), dim=1)
    out, act = (
        torch.empty_like(x),
        (torch.randn(2, topk, i, device=device) * 0.2).bfloat16(),
    )
    if offset:
        x, w13, w2, act = [
            F.pad(a.flatten(), (1, 0))[1:].view_as(a) for a in (x, w13, w2, act)
        ]
    if h % 256 or i % 256:
        if device != "cuda":
            pytest.skip("alignment restriction is specific to the NVIDIA backend")
        with pytest.raises((ValueError, RuntimeError), match="256"):
            infini.ops.moe_decode_dense(
                x,
                w13,
                w2,
                w,
                idx,
                out,
                act,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )
        return

    def run():
        infini.ops.moe_decode_dense(
            x,
            w13,
            w2,
            w,
            idx,
            out,
            act,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )

    run()
    if device == "cuda" and torch.version.cuda:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        out.fill_(float("nan"))
        graph.replay()

    gate, up = torch.einsum("th,tkih->tki", x.float(), w13[idx].float()).chunk(2, -1)
    # Both projections round to BF16 before the activation and route reduction.
    expected = (F.silu(gate.bfloat16().float()) * up.bfloat16().float()).bfloat16()
    torch.testing.assert_close(act.float(), expected.float(), rtol=0.02, atol=0.003)
    experts = torch.einsum(
        "tki,tkhi->tkh", expected.float(), w2[idx].float()
    ).bfloat16()
    torch.testing.assert_close(
        out.float(),
        (experts.float() * w[..., None]).sum(1).bfloat16().float(),
        rtol=0.02,
        atol=0.003,
    )


def test_moe_decode_rejects_oversized_topk_before_launch(device, implementation_index):
    h = 256
    x = torch.zeros((1, h), device=device, dtype=torch.bfloat16)
    act = x.new_ones((1, 33, h))
    with pytest.raises((ValueError, RuntimeError)):
        infini.ops.moe_decode_dense(
            x,
            x.new_zeros((33, 2 * h, h)),
            x.new_zeros((33, h, h)),
            torch.ones((1, 33), device=device),
            torch.zeros((1, 33), device=device, dtype=torch.int32),
            torch.empty_like(x),
            act,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
    torch.testing.assert_close(act, torch.ones_like(act))
