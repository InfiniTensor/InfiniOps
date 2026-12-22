from tests.contract_checks import check_in_child
import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "GroupedRmsNorm"):
    pytest.skip(
        "`GroupedRmsNorm` is not available on this platform", allow_module_level=True
    )

EPS = 1e-6


def _rms(x, w):
    return (F.rms_norm(x.float(), (x.size(-1),), eps=EPS) * w.float()).to(x.dtype)


def test_grouped_rms_norm(device, implementation_index):
    h, g = 2048, 4
    x, w = (
        (torch.randn(2, h * g, device=device) * 0.2).bfloat16(),
        (torch.randn(h * g, device=device) * 0.2).bfloat16(),
    )
    out = torch.empty_like(x)
    infini.ops.grouped_rms_norm(
        x,
        w,
        EPS,
        h,
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(
        out.view(2, g, h).float(),
        _rms(x.view(2, g, h), w.view(g, h)).float(),
        rtol=0.02,
        atol=0.003,
    )


@pytest.mark.parametrize("case", ["dtype", "stride", "zero"])
def test_grouped_rms_norm_invalid(request, case, device, implementation_index):
    x = torch.ones((2, 16), device=device, dtype=torch.bfloat16)
    w = torch.ones(32, device=device, dtype=x.dtype)[::2] if case == "stride" else x[0]
    if check_in_child(request, "nonempty groups|grouped_rms_norm"):
        infini.ops.grouped_rms_norm(
            x,
            w.float() if case == "dtype" else w,
            EPS,
            0 if case == "zero" else 8,
            torch.empty_like(x),
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
