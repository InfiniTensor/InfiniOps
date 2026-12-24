import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "HcBlockGate"):
    pytest.skip(
        "`HcBlockGate` is not available on this platform", allow_module_level=True
    )


def test_hc_block_gate(device, implementation_index):
    h, g = 2048, 4
    up, x, inj = (
        (torch.randn(2, g * h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, g * h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, 8, device=device) * 0.2).bfloat16()[:, :4],
    )
    y, z = (
        (torch.randn(2, h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, g, device=device) * 0.2).bfloat16(),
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
        (up.sigmoid().float() * x.float()).view(2, g, h).mean(1).float(),
        rtol=0.02,
        atol=0.003,
    )
    torch.testing.assert_close(
        z.float(), (2 * inj.float().sigmoid()).float(), rtol=0.02, atol=0.003
    )


def test_ascend_single_decode(device, implementation_index):
    if device != "npu":
        pytest.skip("Requires Ascend")
    gen = torch.Generator().manual_seed(235)
    up, x, inj = [
        (torch.randn(1, width, generator=gen) * 0.2).bfloat16()
        for width in (8192, 8192, 4)
    ]
    y = torch.empty(1, 2048, dtype=torch.bfloat16, device=device)
    z = torch.empty_like(inj, device=device)
    infini.ops.hc_block_gate(
        up.to(device), x.to(device), inj.to(device),
        2048, 4, y, z, stream=get_stream(device),
        implementation_index=implementation_index,
    )
    expected = (up.sigmoid().float() * x.float()).view(1, 4, 2048).mean(1)
    torch.testing.assert_close(y.cpu().float(), expected, rtol=0.02, atol=0.003)
    torch.testing.assert_close(z.cpu(), 2 * inj.sigmoid())
