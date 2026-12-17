import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("weighted_unpermute", (False, True))
def test_moe_permute_and_unpermute(device, weighted_unpermute):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "moe_permute"
    ):
        pytest.skip("requires the Cambricon DeepSeek V4 MoE operators")
    tokens, hidden, experts, topk = 5, 4096, 4, 3
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2, -1], [1, 0, 3], [3, 9, 2], [2, 1, 3], [0, 2, 1]]).int()
    weights = torch.rand(tokens, topk)
    gathered = torch.empty(tokens * topk, hidden, dtype=x.dtype, device=device)
    gathered_w = torch.empty(tokens * topk, dtype=x.dtype, device=device)
    offsets = torch.empty(experts + 1, dtype=torch.int32, device=device)
    row_map = torch.empty_like(ids, device=device)
    permuted_idx = torch.empty(tokens * topk, dtype=torch.int32, device=device)
    expert_map = (
        torch.tensor([1, 0, 2, 3], dtype=torch.int32) if weighted_unpermute else None
    )
    stream = get_stream(gathered.device)
    infini.ops._deepseek_v4.moe_permute(
        x.to(device),
        ids.to(device),
        expert_map.to(device) if expert_map is not None else None,
        0,
        None if weighted_unpermute else weights.to(device),
        gathered,
        offsets,
        row_map,
        permuted_idx,
        None if weighted_unpermute else gathered_w,
        stream=stream,
    )
    out = torch.empty_like(x, device=device)
    infini.ops._deepseek_v4.moe_unpermute(
        gathered,
        weights.to(device) if weighted_unpermute else None,
        row_map.flatten(),
        offsets if weighted_unpermute else None,
        out,
        stream=stream,
    )

    expected_offsets = [0]
    expected_map = torch.full_like(ids, -1)
    for e in range(experts):
        global_expert = e if expert_map is None else (expert_map == e).nonzero().item()
        selected = (ids == global_expert).nonzero()
        first = expected_offsets[-1]
        stop = first + selected.size(0)
        expected_map[selected[:, 0], selected[:, 1]] = torch.arange(first, stop).int()
        torch.testing.assert_close(gathered[first:stop].cpu(), x[selected[:, 0]])
        torch.testing.assert_close(
            permuted_idx[first:stop].cpu(),
            (selected[:, 0] * topk + selected[:, 1]).int(),
        )
        if not weighted_unpermute:
            torch.testing.assert_close(
                gathered_w[first:stop].cpu(), weights[ids == global_expert].bfloat16()
            )
        expected_offsets.append(stop)
    torch.testing.assert_close(row_map.cpu(), expected_map)
    torch.testing.assert_close(offsets.cpu(), torch.tensor(expected_offsets).int())
    valid = (ids >= 0) & (ids < experts)
    total_weight = ((weights if weighted_unpermute else 1.0) * valid).sum(dim=1)
    torch.testing.assert_close(
        out.cpu(), (x.float() * total_weight[:, None]).bfloat16()
    )
