import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_speculative_decisions(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    npu = torch.device(device)
    draft = torch.tensor([5, 6, -1], device=npu)
    target = torch.tensor([5, 8, -1], device=npu)
    bonus = torch.tensor([7, 9, 10], device=npu)
    tokens = torch.empty((3, 2), dtype=torch.int64, device=npu)
    counts = torch.empty(3, dtype=torch.int32, device=npu)
    infini.ops._deepseek_v4.speculative_greedy_sample(
        draft, target, bonus, tokens, counts, stream=get_stream(npu)
    )
    assert tokens.tolist() == [[5, 7], [8, -1], [-1, -1]]
    assert counts.tolist() == [2, 1, 1]
    slots = torch.arange(6, device=npu)
    masked = torch.empty_like(slots)
    infini.ops._deepseek_v4.speculative_mask_rejected_slots(
        slots, counts, masked, stream=get_stream(npu)
    )
    assert masked.tolist() == [0, 1, 2, -1, 4, -1]
    cumulative = torch.tensor([1, 2, 3], dtype=torch.int32, device=npu)
    offsets = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=npu)
    indices = torch.empty_like(counts)
    rejected = torch.empty_like(counts)
    infini.ops._deepseek_v4.speculative_prepare_inputs(
        cumulative, counts, offsets, indices, rejected, stream=get_stream(npu)
    )
    assert indices.tolist() == [1, 2, 4]
    assert rejected.tolist() == [0, 1, 1]
