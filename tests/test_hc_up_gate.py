import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "HcUpGate"):
    pytest.skip("`HcUpGate` is not available on this platform", allow_module_level=True)


@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.smoke
def test_hc_up_gate(device, implementation_index, offset):
    h, g = 2048, 4
    down, w, x, inj = (
        (torch.randn(2, 256 + offset, device=device) * 0.2).bfloat16()[:, offset:],
        (torch.randn(h * g, 256, device=device) * 0.2).bfloat16(),
        (torch.randn(2, h * g, device=device) * 0.2).bfloat16(),
        (torch.randn(2, 8, device=device) * 0.2).bfloat16()[:, :4],
    )
    y, z = (
        (torch.randn(2, h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, g, device=device) * 0.2).bfloat16(),
    )
    up = F.linear(F.silu(down), w)
    infini.ops.hc_up_gate(
        down,
        w,
        x,
        inj,
        h,
        g,
        y,
        z,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(
        y.float(),
        (up.sigmoid().float() * x.float()).view(2, g, h).mean(1).float(),
        rtol=0.02,
        atol=0.003,
    )
    torch.testing.assert_close(
        z.float(), (2 * inj.float().sigmoid()).float(), rtol=0.02, atol=0.003
    )
