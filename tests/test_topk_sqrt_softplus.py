import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("n,e,k", [(1, 7, 1), (4, 128, 3), (32, 384, 6), (255, 896, 8)])
@pytest.mark.parametrize("normalize", [False, True])
def test_topk_sqrt_softplus(device, implementation_index, n, e, k, normalize):
    logits = torch.ones((n, e), device=device, dtype=torch.float32)
    logits[:, ::2] = -3
    if n > 1:
        logits[0] = -200
        logits[1, 0] = 100
        logits[2] = 0
    bias = torch.linspace(2, -2, e, device=device)
    bias[-1] = 5
    scale = 1.5
    weights = logits.new_empty(n, k)
    ids = torch.empty_like(weights, dtype=torch.int32)
    infini.ops.topk_sqrt_softplus(
        logits,
        bias,
        normalize,
        scale,
        weights,
        ids,
        stream=get_stream(logits.device),
        implementation_index=implementation_index,
    )
    raw = torch.nn.functional.softplus(logits).sqrt()
    picked = (raw + bias).topk(k).indices
    expect = raw.gather(1, picked)
    if normalize:
        expect = expect / (expect.sum(-1, keepdim=True) + 1.0e-20)
    torch.testing.assert_close(ids, picked.int())
    torch.testing.assert_close(weights, expect * scale, rtol=1e-5, atol=1e-7)
