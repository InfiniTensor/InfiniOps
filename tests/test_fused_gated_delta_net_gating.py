import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream


@pytest.mark.skipif(
    not hasattr(infini.ops, "FusedGatedDeltaNetGating"), reason="Gating unavailable"
)
def test_ascend_packed_decode(device, implementation_index):
    if device != "npu":
        pytest.skip("Requires Ascend")
    gen = torch.Generator().manual_seed(235)
    for _ in range(5):
        log_a, dt_bias = [
            torch.randn(8, generator=gen).bfloat16() for _ in range(2)
        ]
        ab = torch.randn(1, 1, 16, generator=gen).bfloat16()
        a, b = ab.chunk(2, -1)
        gate, beta = ab.to(device).chunk(2, -1)
        g = torch.empty(1, 1, 8, device=device, dtype=torch.float32)
        out = torch.empty_like(g)
        infini.ops.fused_gated_delta_net_gating(
            log_a.to(device), gate, beta, dt_bias.to(device), 1.0, 20.0, g, out,
            stream=get_stream(device), implementation_index=implementation_index,
        )
        expected = -log_a.float().exp() * F.softplus(a.float() + dt_bias.float())
        torch.testing.assert_close(g.cpu(), expected)
        torch.testing.assert_close(out.cpu(), b.float().sigmoid())
