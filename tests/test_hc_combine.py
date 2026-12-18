import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("s,d", [(2, 17), (4, 5120)])
@pytest.mark.parametrize("post", [True, False])
def test_hc_combine(device, implementation_index, s, d, post):
    rows = 7
    x = torch.randn((rows, s, d), device=device, dtype=torch.bfloat16)
    mix = torch.randn(rows, s * (s + 2), device=device)
    branch = torch.randn((rows, d), device=device, dtype=x.dtype) if post else None
    out = torch.empty_like(x) if post else x.new_empty(rows, d)
    infini.ops.hc_combine(
        x,
        mix,
        branch,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )
    if post:
        ref = branch[:, None, :].float() * mix[:, s : 2 * s, None] + (
            mix[:, 2 * s :].view(rows, s, s, 1) * x[:, :, None, :].float()
        ).sum(1)
    else:
        ref = (mix[:, :s, None] * x.float()).sum(1)
    torch.testing.assert_close(out, ref.to(x.dtype), rtol=0.008, atol=0.0001)
