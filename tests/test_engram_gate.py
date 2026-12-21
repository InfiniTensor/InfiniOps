import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("copies,width", [(2, 17), (4, 5120)])
@pytest.mark.parametrize("inplace", [False, True])
def test_engram_gate(device, implementation_index, copies, width, inplace):
    x = torch.randn((7, copies, width), device=device, dtype=torch.bfloat16)
    kv = torch.randn((7, copies + 1, width), device=device, dtype=x.dtype)
    w = torch.randn((copies, width), device=device)
    eps = 1e-6
    x[0].zero_()
    key = kv[:, :-1].float()

    def norm(a):
        return a * torch.rsqrt(a.square().mean(-1, keepdim=True) + eps)

    dot = (norm(x.float()) * w * norm(key)).sum(-1, keepdim=True) / width**0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    expected = (x.float() + gate * kv[:, -1:, :].float()).bfloat16()
    out = x if inplace else torch.empty_like(x)
    infini.ops.engram_gate(
        x,
        kv.flatten(1),
        w,
        eps,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out, expected, rtol=0.008, atol=1e-4)
