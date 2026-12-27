import infini.ops
import pytest

import torch
from tests.utils import get_stream


def test_scatter_paged_kv_cache(device):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "scatter_paged_kv_cache"
    ):
        pytest.skip("requires Cambricon DeepSeek V4 cache operators")
    cache = torch.full((5, 4, 512), -2, dtype=torch.bfloat16, device=device)
    payload = torch.randn(10, 512, dtype=cache.dtype)
    slots = torch.tensor([13, 14, 15, 4, 5, -1, 8, 9, 10, 11], dtype=torch.int64)
    table = torch.tensor([[3, 1], [2, -1]], device=device, dtype=torch.int32)
    stream = get_stream(cache.device)
    infini.ops._deepseek_v4.scatter_paged_kv_cache(
        payload.to(device), slots.to(device), cache, stream=stream
    )
    readback = torch.empty(2, 5, 512, device=device, dtype=cache.dtype)
    infini.ops._deepseek_v4.gather_paged_kv_cache(
        cache, table, 1, readback, None, stream=stream
    )
    expected = torch.stack(
        (payload[:5], torch.cat((payload[7:], torch.zeros(2, 512).bfloat16())))
    )
    torch.testing.assert_close(readback.cpu(), expected)
