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


def test_hc_combine_weighted_rms_norm(device, implementation_index):
    h, g = 2048, 4
    x, block, inj, w = (
        (torch.randn(2, g * h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, g, device=device) * 0.2).bfloat16(),
        (torch.randn(g * h, device=device) * 0.2).bfloat16(),
    )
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
    ).bfloat16()
    torch.testing.assert_close(
        y.view_as(expected).float(), expected.float(), rtol=0.02, atol=0.003
    )
    torch.testing.assert_close(
        z.view_as(expected).float(),
        _rms(expected, w.view(g, h)).float(),
        rtol=0.02,
        atol=0.003,
    )
