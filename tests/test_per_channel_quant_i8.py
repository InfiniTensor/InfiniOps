import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_per_channel_quant_rounding(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    npu = torch.device(device)
    x = torch.zeros((3, 32), dtype=torch.float16)
    x[0, :3] = torch.tensor([1161 / 1024, -1161 / 1024, 96])
    x[1, :5] = torch.tensor([1.5, -1.5, 2.5, -2.5, 127])
    scale = torch.empty((3, 1), device=npu)
    out = torch.empty_like(x, device=npu, dtype=torch.int8)
    infini.ops.per_channel_quant_i8(x.to(npu), out, scale, stream=get_stream(npu))
    expected = torch.zeros_like(x, dtype=torch.int8)
    expected[0, :3] = torch.tensor([1, -1, 127])
    expected[1, :5] = torch.tensor([2, -2, 3, -3, 127])
    torch.testing.assert_close(out.cpu(), expected)
    torch.testing.assert_close(
        scale.cpu(), torch.tensor([[96 / 127], [1.0], [1e-8]]), atol=0, rtol=1e-6
    )
