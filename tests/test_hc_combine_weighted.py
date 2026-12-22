from tests.contract_checks import check_in_child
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


@pytest.mark.parametrize("bad", ["zero_width", "zero_count", "rows", "dtype", "stride"])
def test_hc_combine_invalid(request, device, implementation_index, bad):
    x = torch.zeros((2, 32), device=device, dtype=torch.bfloat16)
    block = torch.zeros((2, 16), device=device, dtype=x.dtype)
    inj = torch.ones((2, 2), device=device, dtype=x.dtype)
    if bad == "rows":
        block = block[:1]
    if bad == "stride":
        block = x[:, ::2]
    if bad == "dtype":
        inj = inj.float()
    if check_in_child(request, "HC|hc_combine_weighted"):
        infini.ops.hc_combine_weighted(
            x,
            block,
            inj,
            0 if bad == "zero_width" else 16,
            0 if bad == "zero_count" else 2,
            torch.empty_like(x),
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
