import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("tokens", [1, 3, 4, 8, 16, 32, 63])
@pytest.mark.parametrize("stride", [1024, 1536, 1537])
def test_rms_norm_pack_infinilm(tokens, stride, device, implementation_index):
    if torch.device(device).type != "musa":
        pytest.skip("Moore query packing")
    rng = torch.Generator().manual_seed(972 + tokens + stride)
    x = torch.randn(tokens, stride, generator=rng).bfloat16().to(device)[:, :1024]
    if tokens > 1:
        x[0].zero_()
    weight = torch.randn(1024, generator=rng).bfloat16().to(device)
    stream = get_stream(x.device)
    normalized = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=device)
    expected = torch.empty((tokens, 1024), dtype=torch.uint8, device=device)
    expected_scales = torch.empty((tokens, 8), dtype=torch.float32, device=device)
    infini.ops.rms_norm(x, weight, 1e-6, normalized, stream=stream)
    infini.ops._deepseek_v4.block_quant(
        normalized, 128, expected, expected_scales, stream=stream
    )
    actual = torch.empty_like(expected)
    scales = torch.empty_like(expected_scales)
    infini.ops._deepseek_v4.rms_norm_pack_infinilm(
        x,
        weight,
        1e-6,
        actual,
        scales,
        stream=stream,
        implementation_index=implementation_index,
    )
    assert torch.equal(expected.cpu(), actual.cpu())
    assert torch.equal(expected_scales.cpu(), scales.cpu())
