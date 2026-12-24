import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "HcCombineWeightedRmsNorm"):
    pytest.skip(
        "`HcCombineWeightedRmsNorm` is not available on this platform",
        allow_module_level=True,
    )

EPS = 1e-6


def _rms(x, w):
    return (F.rms_norm(x.float(), (x.size(-1),), eps=EPS) * w.float()).to(x.dtype)


@pytest.mark.parametrize(
    "h,dtype,offset",
    [
        (2048, torch.bfloat16, 0),
        (2048, torch.bfloat16, 1),
        (1024, torch.float32, 0),
        (2048, torch.float32, 0),
        (4096, torch.float64, 0),
    ],
)
@pytest.mark.smoke
def test_hc_combine_weighted_rms_norm(device, implementation_index, h, dtype, offset):
    g = 4
    x, block, inj, w = (
        (torch.randn(2, g * h, device=device) * 0.2).to(dtype),
        (torch.randn(2, h, device=device) * 0.2).to(dtype),
        (torch.randn(2, g, device=device) * 0.2).to(dtype),
        (torch.randn(g * h, device=device) * 0.2).to(dtype),
    )
    if offset:
        x = F.pad(x.flatten(), (offset, 0))[offset:].view_as(x)
    y, z = (torch.empty_like(x), torch.empty_like(x))
    infini.ops.hc_combine_weighted_rms_norm(
        x,
        block,
        inj,
        w,
        h,
        g,
        EPS,
        y,
        z,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    with pytest.raises((ValueError, RuntimeError), match="HC channel"):
        infini.ops.hc_combine_weighted_rms_norm(
            x,
            block,
            inj,
            w[:h],
            h,
            g,
            EPS,
            y,
            z,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
    expected = (
        x.view(2, g, h).float() + block[:, None].float() * inj[:, :, None].float()
    ).to(dtype)
    torch.testing.assert_close(
        y.view_as(expected).float(), expected.float(), rtol=0.02, atol=0.003
    )
    torch.testing.assert_close(
        z.view_as(expected).float(),
        _rms(expected, w.view(g, h)).float(),
        rtol=0.02,
        atol=0.003,
    )


def test_ascend_single_decode_group_weights(device, implementation_index):
    if device != "npu":
        pytest.skip("Requires Ascend")
    gen = torch.Generator().manual_seed(234)
    x, block, inj, w = [
        torch.randn(shape, generator=gen).bfloat16()
        for shape in ((1, 8192), (1, 2048), (1, 4), (8192,))
    ]
    z = torch.empty_like(x, device=device)
    y = torch.empty_like(z)
    infini.ops.hc_combine_weighted_rms_norm(
        x.to(device), block.to(device), inj.to(device), w.to(device),
        2048, 4, EPS, y, z, stream=get_stream(device),
        implementation_index=implementation_index,
    )
    r = (x.view(4, -1).float() + block.float() * inj.view(4, 1).float()).bfloat16()
    scale = torch.rsqrt(r.float().square().mean(-1, keepdim=True) + EPS)
    norm = (r.float() * scale).view_as(x) * w.float()
    torch.testing.assert_close(y.cpu(), r.view_as(x), rtol=0, atol=0)
    torch.testing.assert_close(z.cpu(), norm.bfloat16())
