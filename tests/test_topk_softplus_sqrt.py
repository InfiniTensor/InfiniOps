import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("tokens", (4, 32))
@pytest.mark.parametrize("renormalize", (False, True))
@pytest.mark.parametrize("ties", (False, True))
def test_topk_softplus_sqrt(device, tokens, renormalize, ties):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "topk_softplus_sqrt"
    ):
        pytest.skip("requires the Cambricon softplus-sqrt top-k router")
    logits = torch.randn(tokens, 256, dtype=torch.bfloat16)
    bias = torch.randn(256)
    if ties:
        # Include equal maxima in different vector lanes and an all-tied row.
        logits.zero_()
        logits[1, [255, 128, 127, 32, 31, 0, 64]] = 1
        bias.zero_()
    weights = torch.empty(tokens, 6, dtype=torch.float32, device=device)
    indices = torch.empty_like(weights, dtype=torch.int32)
    source_rows = torch.empty_like(indices)
    padding = torch.arange(tokens) == 0
    scaling = 1.5
    infini.ops._deepseek_v4.topk_softplus_sqrt(
        logits.to(device),
        renormalize,
        scaling,
        bias.to(device),
        None,
        None,
        padding.to(device),
        None,
        weights,
        indices,
        source_rows,
        stream=get_stream(weights.device),
    )

    scores = torch.nn.functional.softplus(logits.float()).sqrt()
    expected_idx = (scores + bias).argsort(dim=1, descending=True, stable=True)[:, :6]
    expected_weights = scores.gather(1, expected_idx)
    if renormalize:
        expected_weights /= expected_weights.sum(1, keepdim=True) + 1e-9
    expected_weights *= scaling
    expected_idx[padding] = -1
    expected_weights[padding] = 0
    expected_source_rows = torch.arange(tokens)[:, None] + tokens * torch.arange(6)
    torch.testing.assert_close(indices.cpu(), expected_idx.int())
    torch.testing.assert_close(source_rows.cpu(), expected_source_rows.int())
    torch.testing.assert_close(weights.cpu(), expected_weights, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("fused_projection", (False, True))
def test_topk_softplus_sqrt_hash(device, fused_projection):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "topk_softplus_sqrt"
    ):
        pytest.skip("requires the Cambricon softplus-sqrt hash routing")
    tokens, experts, hidden, topk = 12, 256, 512, 6
    ids = torch.randint(16, (tokens,), dtype=torch.int64)
    table = torch.stack([torch.randperm(experts)[:topk] for _ in range(16)]).int()
    if fused_projection:
        input_tensor = torch.randn(tokens, hidden, dtype=torch.bfloat16)
        projection = torch.randn(experts, hidden, dtype=torch.bfloat16) / hidden**0.5
        logits = (input_tensor.float() @ projection.float().T).to(torch.bfloat16)
    else:
        input_tensor = torch.randn(tokens, experts, dtype=torch.bfloat16)
        projection = None
        logits = input_tensor
    weights = torch.empty(tokens, topk, dtype=torch.float32, device=device)
    indices = torch.empty_like(weights, dtype=torch.int32)
    infini.ops._deepseek_v4.topk_softplus_sqrt(
        input_tensor.to(device),
        True,
        1.0,
        None,
        ids.to(device),
        table.to(device),
        None,
        projection.to(device) if projection is not None else None,
        weights,
        indices,
        None,
        stream=get_stream(weights.device),
    )

    expected_idx = table[ids]
    picked_logits = logits.float().gather(1, expected_idx.long())
    expected_weights = torch.nn.functional.softplus(picked_logits).sqrt()
    expected_weights /= expected_weights.sum(1, keepdim=True) + 1e-9
    torch.testing.assert_close(indices.cpu(), expected_idx)
    torch.testing.assert_close(weights.cpu(), expected_weights, atol=0.001, rtol=0.005)
