import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_constant_swiglu(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    x = torch.ones(4, 512, dtype=torch.int32, device=device)
    packed = torch.empty(4, 256, dtype=torch.int8, device=device)
    scale = torch.empty(4, device=device)
    infini.ops._deepseek_v4.dequant_swiglu_quant_dense(
        x,
        torch.ones(512, device=device),
        torch.ones(4, device=device),
        10.0,
        packed,
        scale,
        stream=get_stream(x.device),
    )
    assert packed.cpu().eq(127).all()
    torch.testing.assert_close(
        scale.cpu() * 127, torch.sigmoid(torch.ones(4)), atol=0.002, rtol=0.002
    )
