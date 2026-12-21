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


@pytest.mark.parametrize("width", (3696, 8192))
@pytest.mark.parametrize("rows", (1, 4, 16, 17))
def test_moore_decode_quant(device, width, rows):
    if device != "musa":
        pytest.skip("Moore decode quantization")
    x = torch.randn(rows, width, dtype=torch.bfloat16)
    x[0].zero_()
    if rows > 1:
        x[1, -5:] = torch.tensor([0.5, -0.5, 1.5, -1.5, 127])
    # Compare with the existing large-batch implementation, including tie
    # rounding and the all-zero scale. Check all output bytes.
    padded = torch.zeros(32, width, dtype=x.dtype)
    padded[:rows] = x
    data = padded.to(device)

    def quantize(t):
        codes = torch.empty_like(t, dtype=torch.int8)
        scales = torch.empty(t.size(0), 1, device=device)
        infini.ops.per_channel_quant_i8(t, codes, scales, stream=get_stream(t.device))
        return codes.cpu(), scales.cpu()

    expected = quantize(data)
    actual = quantize(data[:rows])
    for result, ref in zip(actual, expected):
        torch.testing.assert_close(result, ref[:rows], rtol=0, atol=0)
