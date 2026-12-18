import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("smooth", [False, True])
def test_rms_norm_dynamic_quant(device, smooth):
    if device != "npu":
        pytest.skip("Ascend kernels")

    npu = torch.device(device)
    x = torch.ones((4, 4096), dtype=torch.bfloat16, device=npu)
    gamma = torch.ones_like(x[0])
    factor = gamma * 2 if smooth else None
    bias = gamma if smooth else None
    out = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty(4, device=npu)
    infini.ops._deepseek_v4.rms_norm_dynamic_quant(
        x, gamma, factor, bias, 1e-6, out, scale, stream=get_stream(npu)
    )
    assert out.cpu().eq(127).all()
    torch.testing.assert_close(
        scale.cpu() * 127, torch.full((4,), 4.0 if smooth else 1.0), rtol=0.01, atol=0
    )
