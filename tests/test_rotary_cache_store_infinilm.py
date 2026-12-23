import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("tokens", [1, 4, 8, 16, 32, 63, 64, 80])
@pytest.mark.parametrize("page_size", [0, 2, 64])
def test_rotary_cache_store_infinilm(tokens, page_size, device, implementation_index):
    if torch.device(device).type != "musa":
        pytest.skip("Moore decode specialization")
    rng = torch.Generator().manual_seed(792 + tokens + page_size)
    dim, dtype = (512, torch.bfloat16) if page_size else (128, torch.float32)
    x = torch.randn(tokens, dim, generator=rng).to(dtype)
    x[0].zero_()
    weight = torch.randn(dim, generator=rng).to(dtype).to(device)
    positions = torch.randint(0, 256, (tokens,), generator=rng).to(device)
    table = torch.randn(256, 64, generator=rng).to(device)
    slots = torch.randperm(256, generator=rng)[:tokens]
    slots[1::3] = -1
    slot_ids = slots.to(device)
    stream = get_stream(weight.device)
    normalized = torch.empty(tokens, dim, dtype=torch.bfloat16, device=device)
    args = (x.to(device), weight, positions, table)
    infini.ops._deepseek_v4.rms_norm_rotary_infinilm(
        *args, 1e-6, normalized, stream=stream
    )
    if page_size:
        stride = (page_size * 584 + 575) // 576 * 576
        cache = torch.full(
            (256 // page_size, stride), 197, dtype=torch.uint8, device=device
        )
        expected = cache.clone()
        infini.ops._deepseek_v4.mla_cache_store_infinilm(
            normalized, slot_ids, page_size, expected, stream=stream
        )
        dest = (page_size, cache)
    else:
        packed = torch.empty(tokens, dim, dtype=torch.uint8, device=device)
        factors = torch.empty(tokens, 1, device=device)
        infini.ops._deepseek_v4.block_quant(
            normalized, 128, packed, factors, stream=stream
        )
        cache = torch.full((256, dim), 197, dtype=torch.uint8, device=device)
        scales = torch.full((256,), -1.0, device=device)
        expected, expected_scales = cache.cpu(), scales.cpu()
        valid = slots >= 0
        expected[slots[valid]] = packed.cpu()[valid]
        expected_scales[slots[valid]] = factors.cpu()[valid, 0]
        dest = (cache, scales)
    infini.ops._deepseek_v4.rotary_cache_store_infinilm(
        *args,
        slot_ids,
        1e-6,
        *dest,
        stream=stream,
        implementation_index=implementation_index,
    )
    assert torch.equal(cache.cpu(), expected.cpu())
    if not page_size:
        assert torch.equal(scales.cpu(), expected_scales)
