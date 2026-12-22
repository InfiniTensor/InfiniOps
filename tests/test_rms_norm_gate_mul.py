import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "RmsNormGateMul"):
    pytest.skip(
        "`RmsNormGateMul` is not available on this platform", allow_module_level=True
    )

EPS = 1e-6


def _rms(x, w):
    return (F.rms_norm(x.float(), (x.size(-1),), eps=EPS) * w.float()).to(x.dtype)


@pytest.mark.parametrize("sigmoid", [True, False])
def test_rms_norm_gate_mul(sigmoid, device, implementation_index):
    x, w, gate = (
        (torch.randn(6, 128, device=device) * 0.2).bfloat16(),
        (torch.randn(128, device=device) * 0.2).bfloat16(),
        (torch.randn(2, 3, 256, device=device) * 0.2).bfloat16()[:, :, :128],
    )
    y = torch.empty_like(x)
    infini.ops.rms_norm_gate_mul(
        x,
        w,
        gate,
        EPS,
        sigmoid,
        y,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    act = gate.sigmoid() if sigmoid else F.silu(gate)
    torch.testing.assert_close(
        y.float(), (_rms(x, w) * act.reshape_as(x)).float(), rtol=0.02, atol=0.003
    )


@pytest.mark.parametrize("rows", [0, 3])
def test_strided_weight_and_empty_rows(rows, device, implementation_index):
    x = torch.randn(rows, 128, dtype=torch.bfloat16, device=device)
    w = torch.arange(256, dtype=x.dtype, device=device)[::2]
    gate = torch.randn(rows, 1, 128, dtype=x.dtype, device=device)
    y = torch.empty_like(x)
    infini.ops.rms_norm_gate_mul(
        x,
        w,
        gate,
        EPS,
        True,
        y,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    if rows:
        torch.testing.assert_close(
            y.float(),
            (_rms(x, w) * gate.sigmoid().reshape_as(x)).float(),
            rtol=0.02,
            atol=0.003,
        )
    else:
        assert y.numel() == 0
