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
