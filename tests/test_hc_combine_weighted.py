import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "HcCombineWeighted"):
    pytest.skip(
        "`HcCombineWeighted` is not available on this platform", allow_module_level=True
    )


def test_hc_combine_weighted(device, implementation_index):
    h, g = 2048, 4
    x, block, inj = (
        (torch.randn(2, g * h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, g, device=device) * 0.2).bfloat16(),
    )
    y = torch.empty_like(x)
    infini.ops.hc_combine_weighted(
        x,
        block,
        inj,
        h,
        g,
        y,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    expected = (
        x.view(2, g, h).float() + block[:, None].float() * inj[:, :, None].float()
    ).bfloat16()
    torch.testing.assert_close(
        y.view_as(expected).float(), expected.float(), rtol=0.02, atol=0.003
    )
