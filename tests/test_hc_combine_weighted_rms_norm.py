from tests.contract_checks import check_in_child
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
def test_hc_combine_weighted_rms_norm(
    request, device, implementation_index, h, dtype, offset
):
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
    if check_in_child(request, "HC channel"):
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
