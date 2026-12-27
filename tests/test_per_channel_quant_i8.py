import infini.ops
import pytest
import torch

from tests.utils import cuda_family_platform, get_stream


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [257, 4096])
def test_per_channel_quant_i8(dtype, width, device):
    if device != "cuda" or not hasattr(infini.ops, "per_channel_quant_i8"):
        pytest.skip("requires per-channel INT8 quantization on a CUDA backend")
    if (
        dtype == torch.bfloat16
        and cuda_family_platform(infini.ops.PerChannelQuantI8) == "nvidia"
        and torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("NVIDIA BF16 quantization requires SM80 or newer")
    x = torch.zeros((3, width), dtype=dtype, device=device)
    x[1, :4] = torch.tensor([0.5, -0.5, 1.5, -1.5], device=device)
    x[1, -1] = 127
    x[2, -1] = -63.5
    packed = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((3, 1), dtype=torch.float32, device=device)
    infini.ops.per_channel_quant_i8(x, packed, scale, stream=get_stream(device))
    expected = torch.zeros_like(packed)
    expected[1, :4] = torch.tensor([1, -1, 2, -2], device=device)
    expected[1, -1] = 127
    expected[2, -1] = -127
    torch.testing.assert_close(packed, expected)
    reference = torch.tensor([[1e-8], [1.0], [0.5]], device=device)
    torch.testing.assert_close(scale, reference, rtol=1e-6, atol=0)
