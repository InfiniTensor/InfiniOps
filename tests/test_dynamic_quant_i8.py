import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_dynamic_quant_i8(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    npu = torch.device(device)
    x = torch.ones((4, 256), dtype=torch.bfloat16, device=npu)
    out = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty(4, device=npu)
    infini.ops._deepseek_v4.dynamic_quant_i8(x, out, scale, stream=get_stream(npu))
    assert out.cpu().eq(127).all()
    torch.testing.assert_close(scale.cpu() * 127, torch.ones(4))
