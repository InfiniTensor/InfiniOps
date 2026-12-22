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


@pytest.mark.parametrize("width", (129, 4096))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_per_channel_quant_i8(device, width, dtype):
    if device != "mlu" or not hasattr(infini.ops, "per_channel_quant_i8"):
        pytest.skip("requires Cambricon per-channel INT8 quantization")
    x = torch.randn(4, width, dtype=dtype)
    x[0] = 0
    x[1, 0] = 127.0
    x[1, 1:3] = torch.tensor([-1.5, 1.5], dtype=dtype)
    packed = torch.empty(x.shape, dtype=torch.int8, device=device)
    scales = torch.empty(x.size(0), 1, dtype=torch.float32, device=device)
    infini.ops.per_channel_quant_i8(
        x.to(device), packed, scales, stream=get_stream(packed.device)
    )
    reference_scale = (x.float().abs().amax(dim=1, keepdim=True) / 127).clamp_min(1e-8)
    scaled = x.float() * reference_scale.reciprocal()
    reference = (scaled.sign() * (scaled.abs() + 0.5).floor().clamp(max=127)).to(
        torch.int8
    )
    torch.testing.assert_close(scales.cpu(), reference_scale)
    torch.testing.assert_close(packed.cpu(), reference)
