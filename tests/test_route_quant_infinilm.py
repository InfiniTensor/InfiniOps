import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("tokens", [1, 4, 8, 16, 32, 64, 80])
@pytest.mark.parametrize("ties", [False, True])
def test_route_quant_infinilm(tokens, ties, device, implementation_index):
    if torch.device(device).type != "musa":
        pytest.skip("Moore decode specialization")
    generator = torch.Generator().manual_seed(tokens + 2601)
    logits = torch.randn(tokens, 256, generator=generator)
    if ties:
        logits.round_()
        logits[0].zero_()
    logits = logits.to(device)
    bias = (
        torch.zeros(256, device=device)
        if ties
        else torch.randn(256, generator=generator).to(device)
    )
    x = torch.randn(tokens, 4096, generator=generator).bfloat16().to(device)
    stream = get_stream(x.device)
    weights = torch.empty(tokens, 6, device=device)
    ids = torch.empty(tokens, 6, device=device, dtype=torch.int32)
    packed = torch.empty_like(x, dtype=torch.uint8)
    scales = torch.empty(tokens, 32, device=device)
    infini.ops._deepseek_v4.topk_softplus_sqrt_fp8(
        logits, bias, None, None, 1.5, weights, ids, stream=stream
    )
    infini.ops._deepseek_v4.block_quant(x, 128, packed, scales, stream=stream)
    expected = (weights, ids, packed, scales)
    actual = [torch.empty_like(t) for t in expected]
    infini.ops._deepseek_v4.route_quant_infinilm(
        logits,
        bias,
        x,
        1.5,
        *actual,
        stream=stream,
        implementation_index=implementation_index,
    )
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    if ties:
        assert actual[1][0].tolist() == list(range(6))
