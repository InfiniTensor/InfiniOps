import infini.ops
import pytest

import torch
from tests.contract_checks import check_in_child
from tests.utils import get_stream

if not hasattr(infini.ops, "TopkSoftmaxSharedRoute"):
    pytest.skip(
        "`TopkSoftmaxSharedRoute` is not available on this platform",
        allow_module_level=True,
    )


@pytest.mark.parametrize("rows, stride", [(1, 257), (2, 272)])
def test_merged_rows(device, implementation_index, rows, stride):
    both = torch.arange(257, device=device, dtype=torch.bfloat16).view(1, -1)
    packed = torch.zeros(rows, stride, device=device, dtype=both.dtype)
    packed[0, :257] = both[0]

    if rows == 2:
        packed[1, :257] = both[0].flip(0)

    both = packed[:, :257]
    weights = torch.empty((rows, 9), device=device, dtype=torch.float32)
    ids = torch.empty_like(weights, dtype=torch.int32)
    infini.ops.topk_softmax_shared_route(
        both[:, :256],
        None,
        None,
        both[:, 256:],
        True,
        256,
        weights,
        ids,
        torch.empty_like(ids),
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(weights[:, 8], both[:, 256].float().sigmoid())

    if rows == 2:
        torch.testing.assert_close(
            ids[1, :8], torch.arange(8, device=device, dtype=torch.int32)
        )
        torch.testing.assert_close(weights[1, :8], both[1, :8].float().softmax(0))

    torch.testing.assert_close(
        ids[0, :8], torch.arange(255, 247, -1, device=device, dtype=torch.int32)
    )
    torch.testing.assert_close(
        weights[0, :8], both[0, 248:256].float().flip(0).softmax(0)
    )


def test_topk_softmax_shared_route(device, implementation_index):
    x = torch.tensor([[1, 3, 5, 7], [4, 2, 3, 1]], dtype=torch.bfloat16, device=device)
    logits = (torch.randn(2, 4, device=device) * 0.2).bfloat16()[:, :1]
    weights = torch.empty(2, 3, dtype=torch.float32, device=device)
    indices = torch.empty_like(weights, dtype=torch.int32)
    positions = torch.empty_like(indices)
    mask = torch.tensor([False, True], dtype=torch.bool, device=device)
    infini.ops.topk_softmax_shared_route(
        x,
        None,
        mask,
        logits,
        True,
        4,
        weights,
        indices,
        positions,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    values, selected = x.float().topk(2)
    selected[1] = -1
    torch.testing.assert_close(indices[:, :2], selected.int())
    torch.testing.assert_close(
        positions,
        torch.tensor([[0, 2, 4], [1, 3, 5]], dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(
        weights[:, :2].float(), values.softmax(1).float(), rtol=0.02, atol=0.003
    )
    torch.testing.assert_close(
        weights[:1, 2:].float(),
        logits[:1].float().sigmoid().float(),
        rtol=0.02,
        atol=0.003,
    )
    assert indices[0, 2] == 4
    assert indices[1, 2] == -1
    assert weights[1, 2] == 0


@pytest.mark.parametrize(
    "bad", ["positions", "dtype", "shape", "noncontiguous", "device", "logits"]
)
def test_rejects_invalid_metadata(request, bad, device, implementation_index):
    x, logits = (
        (torch.randn(2, 4, device=device) * 0.2).bfloat16(),
        (torch.randn(2, 1, device=device) * 0.2).bfloat16(),
    )
    mask = torch.zeros(2, dtype=torch.bool, device=device)
    weights = torch.empty(2, 3, dtype=torch.float32, device=device)
    indices = weights.int()
    positions = torch.empty_like(indices)
    if bad == "positions":
        positions = positions.long()
    if bad == "dtype":
        mask = mask.int()
    if bad == "shape":
        mask = mask[:, None]
    if bad == "noncontiguous":
        mask = mask.repeat(2)[::2]
    if bad == "device":
        mask = mask.cpu()
    if bad == "logits":
        logits = logits.float()
    if check_in_child(request, "is_padding|token_expert_indices|shared logits|device"):
        infini.ops.topk_softmax_shared_route(
            x,
            None,
            mask,
            logits,
            True,
            4,
            weights,
            indices,
            positions,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
