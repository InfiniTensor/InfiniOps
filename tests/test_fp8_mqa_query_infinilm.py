import infini.ops
import torch

from tests.test_block_quant import reference
from tests.utils import get_stream


def test_fp8_mqa_query_infinilm(device, implementation_index):
    x = torch.arange(256).reshape(2, 1, 128).bfloat16()
    projection = torch.tensor([[2.0, 0.0], [3.0, 0.0]], device=device)[:, :1]
    query = torch.empty(4, 1, 128, dtype=torch.uint8, device=device)
    weights = torch.empty(4, 1, device=device)
    infini.ops._deepseek_v4.fp8_mqa_query_infinilm(
        x.to(device),
        torch.tensor([0, 1], device=device),
        torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device),
        projection,
        torch.tensor([0.5, 0.25], device=device),
        2,
        query,
        weights,
        stream=get_stream(query.device),
        implementation_index=implementation_index,
    )
    x[1, 0, -2:] = torch.tensor([-255, 254])
    expected, scales = reference(x, 128)
    query, weights = query.cpu(), weights.cpu()
    torch.testing.assert_close(query[::2], expected)
    torch.testing.assert_close(weights[::2], projection.cpu() * scales[..., 0] / 8)
    assert not query[1::2].any()
    assert not weights[1::2].any()
