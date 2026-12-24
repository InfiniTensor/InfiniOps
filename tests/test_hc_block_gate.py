import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "HcBlockGate"):
    pytest.skip(
        "`HcBlockGate` is not available on this platform", allow_module_level=True
    )


@pytest.mark.parametrize("rows", [2, 512])
def test_hc_block_gate(device, implementation_index, rows):
    h, g = 2048, 4
    up, x, inj = (
        (torch.randn(rows, g * h, device=device) * 0.2).bfloat16(),
        (torch.randn(rows, g * h, device=device) * 0.2).bfloat16(),
        (torch.randn(rows, 8, device=device) * 0.2).bfloat16()[:, :4],
    )
    y, z = (
        (torch.randn(rows, h, device=device) * 0.2).bfloat16(),
        (torch.randn(rows, g, device=device) * 0.2).bfloat16(),
    )
    infini.ops.hc_block_gate(
        up,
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
        (up.sigmoid().float() * x.float()).view(rows, g, h).mean(1).float(),
        rtol=0.02,
        atol=0.003,
    )
    torch.testing.assert_close(
        z.float(), (2 * inj.float().sigmoid()).float(), rtol=0.02, atol=0.003
    )
