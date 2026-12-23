import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("query_len", (1, 9))
@pytest.mark.parametrize("explicit_positions", (False, True))
def test_sliding_window_mla(device, query_len, explicit_positions):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "sliding_window_mla"
    ):
        pytest.skip("requires the Cambricon sliding-window MLA operator")

    key_len, heads, dim, window = 17, 4, 512, 8
    scale = dim**-0.5
    q = torch.randn((2, query_len, heads, dim), dtype=torch.bfloat16)
    kv = torch.randn((2, key_len, 1, dim), dtype=torch.bfloat16)
    sink = torch.linspace(-1, 1, heads)
    q_pos = torch.arange(100 - query_len + 1, 101, dtype=torch.int64)
    k_pos = torch.arange(100 - key_len + 1, 101, dtype=torch.int64)
    if explicit_positions:
        k_pos[::3] -= 11
    frequencies = (10000.0 ** (-torch.arange(32, dtype=torch.float32) / 32)).tolist()
    out = torch.empty_like(q, device=device)
    infini.ops._deepseek_v4.sliding_window_mla(
        q.to(device),
        kv.to(device),
        sink.to(device),
        q_pos.to(device),
        k_pos.to(device) if explicit_positions else None,
        window,
        scale,
        frequencies,
        out,
        stream=get_stream(out.device),
    )

    keys = kv[:, :, 0].float()
    scores = torch.einsum("bqhd,bkd->bqhk", q.float(), keys) * scale
    allowed = (k_pos[None] <= q_pos[:, None]) & (k_pos[None] > q_pos[:, None] - window)
    scores.masked_fill_(~allowed[None, :, None, :], -torch.inf)
    scores = torch.cat((scores, sink.expand(2, query_len, heads)[..., None]), -1)
    result = torch.einsum("bqhk,bkd->bqhd", scores.softmax(-1)[..., :-1], keys)
    angles = -q_pos.float().view(1, query_len, 1, 1) * torch.tensor(frequencies)
    even, odd = result[..., -64::2].clone(), result[..., -63::2].clone()
    result[..., -64::2] = even * angles.cos() - odd * angles.sin()
    result[..., -63::2] = odd * angles.cos() + even * angles.sin()
    torch.testing.assert_close(out.cpu(), result.to(q.dtype), atol=0.025, rtol=0.04)


def test_paged_sliding_window_mla_decode(device):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "gather_paged_kv_cache"
    ):
        pytest.skip("requires Cambricon paged cache and sliding-window MLA")
    window, heads, dim, block_size = 8, 4, 512, 4
    query = torch.randn(2, 1, heads, dim, device=device, dtype=torch.bfloat16)
    cache = torch.randn(5, block_size, dim, device=device, dtype=torch.bfloat16)
    table = torch.tensor([[1, -1, -1], [2, 0, 4]], device=device, dtype=torch.int32)
    positions = torch.tensor([1, 9], device=device, dtype=torch.int64)
    keys = torch.empty(2, window, dim, device=device, dtype=torch.bfloat16)
    sinks = torch.randn(heads, device=device)
    frequencies = (10000.0 ** (-torch.arange(32, dtype=torch.float32) / 32)).tolist()
    stream = get_stream(query.device)
    out = torch.empty_like(query)

    infini.ops._deepseek_v4.gather_paged_kv_cache(
        cache, table, 0, keys, positions, stream=stream
    )
    infini.ops._deepseek_v4.sliding_window_mla(
        query,
        keys.unsqueeze(2),
        sinks,
        positions.view(2, 1),
        None,
        window,
        dim**-0.5,
        frequencies,
        out,
        stream=stream,
    )

    cache_cpu = cache.cpu()
    compact_keys = [
        cache_cpu[1, :2],
        torch.cat((cache_cpu[2, 2:], cache_cpu[0], cache_cpu[4, :2])),
    ]
    for row, compact in enumerate(compact_keys):
        key_count = compact.shape[0]
        torch.testing.assert_close(keys[row, :key_count].cpu(), compact)
        torch.testing.assert_close(
            keys[row, key_count:].cpu(), torch.zeros_like(keys[row, key_count:].cpu())
        )
        expected = torch.empty_like(query[row : row + 1])
        infini.ops._deepseek_v4.sliding_window_mla(
            query[row : row + 1],
            compact.to(device).reshape(1, key_count, 1, dim),
            sinks,
            positions[row : row + 1],
            None,
            window,
            dim**-0.5,
            frequencies,
            expected,
            stream=stream,
        )
        torch.testing.assert_close(
            out[row : row + 1].cpu(), expected.cpu(), rtol=0, atol=0
        )
