import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("window", (1, 128, 256))
@pytest.mark.parametrize("with_sink", (False, True))
def test_single_query_cached_kv_attn(window, with_sink, device, implementation_index):
    if device != "mlu":
        pytest.skip("requires the Cambricon paged decode implementation")

    lengths = [1, 128, 254, 257, 300, 512, 513, 768]
    batch = len(lengths)
    heads, dim, pages, page_size = 8, 512, 31, 256
    q = torch.randn(batch, 1, heads, dim, dtype=torch.bfloat16)
    k = torch.randn(pages, page_size, 1, dim, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    tables = torch.stack([torch.randperm(pages)[:3] for _ in lengths]).int()
    lens = torch.tensor(lengths, dtype=torch.int32)
    sink = torch.randn(heads, dtype=torch.float32) if with_sink else None
    q_mlu, k_mlu, v_mlu, tables_mlu, lens_mlu = (
        x.to(device) for x in (q, k, v, tables, lens)
    )
    out = torch.empty_like(q_mlu)
    scale = dim**-0.5

    infini.ops._deepseek_v4.single_query_cached_kv_attn(
        q_mlu,
        k_mlu,
        v_mlu,
        tables_mlu,
        lens_mlu,
        window - 1,
        scale,
        sink.to(device) if sink is not None else None,
        [],
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )

    expected = torch.empty_like(q)
    for batch_index, length in enumerate(lengths):
        positions = torch.arange(max(0, length - window), length)
        indices = tables[batch_index, positions // page_size].long()
        rows = positions % page_size
        scores = q[batch_index, 0].float() @ k[indices, rows, 0].float().T * scale
        if sink is not None:
            scores = torch.cat((scores, sink[:, None]), dim=-1)
        values = v[indices, rows, 0].float()
        result = scores.softmax(-1)[:, : len(rows)] @ values
        expected[batch_index, 0] = result.to(q.dtype)
    torch.testing.assert_close(out.cpu(), expected, rtol=0.025, atol=0.004)
