import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "MoeDecodeDense"):
    pytest.skip(
        "`MoeDecodeDense` is not available on this platform", allow_module_level=True
    )


@pytest.mark.parametrize("h,i", [(256, 256), (128, 256), (256, 128)])
def test_moe_decode_dense(h, i, device, implementation_index):
    x, w13, w2 = (
        (torch.randn(2, h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, 2 * i, h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, h, i, device=device) * 0.2).bfloat16(),
    )
    w = torch.tensor([[0.3, 0.7], [0.8, 0.2]], dtype=torch.float32, device=device)
    idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
    out, act = (
        torch.empty_like(x),
        (torch.randn(2, 2, i, device=device) * 0.2).bfloat16(),
    )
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
