import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "TopkSoftmaxSharedRoute"):
    pytest.skip(
        "`TopkSoftmaxSharedRoute` is not available on this platform",
        allow_module_level=True,
    )


def test_single_merged_row(device, implementation_index):
    both = torch.arange(257, device=device, dtype=torch.bfloat16).view(1, -1)
    weights = torch.empty((1, 9), device=device, dtype=torch.float32)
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
        weights[:, 2:].float(), logits.float().sigmoid().float(), rtol=0.02, atol=0.003
    )
    assert torch.all(indices[:, 2] == 4)


@pytest.mark.parametrize(
    "bad", ["positions", "dtype", "shape", "noncontiguous", "device", "logits"]
)
def test_rejects_invalid_metadata(bad, device, implementation_index):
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
    with pytest.raises(
        (ValueError, RuntimeError),
        match="is_padding|token_expert_indices|shared logits|device",
    ):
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


@pytest.mark.parametrize("renormalize", [False, True])
def test_ascend_shared_decode(device, implementation_index, renormalize):
    if device != "npu":
        pytest.skip("Requires Ascend")
    gate = torch.arange(256).float().div(64).bfloat16().view(1, -1)
    logits = torch.tensor([[-0.75]], dtype=torch.bfloat16)
    weights = torch.empty(1, 9, device=device, dtype=torch.float32)
    ids = torch.empty_like(weights, dtype=torch.int32)
    positions = torch.empty_like(ids)
    infini.ops.topk_softmax_shared_route(
        gate.to(device), None, None, logits.to(device), renormalize, 256,
        weights, ids, positions, stream=get_stream(device),
        implementation_index=implementation_index,
    )
    values, indices = gate.float().softmax(-1).topk(8)
    if renormalize:
        values /= values.sum()
    expected = torch.cat((values, logits.float().sigmoid()), 1)
    torch.testing.assert_close(weights.cpu(), expected, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ids.cpu()[0, :8], indices.int()[0])
    assert ids.cpu()[0, 8].item() == 256
    torch.testing.assert_close(positions.cpu()[0], torch.arange(9, dtype=torch.int32))


@pytest.mark.parametrize("rows", [4, 65, 4096])
def test_ascend_prefill_shared_route(device, implementation_index, rows):
    if device != "npu":
        pytest.skip("Requires Ascend")
    gen = torch.Generator().manual_seed(341)
    x = torch.randn(rows, 256, generator=gen).bfloat16()
    shared = torch.randn(rows, 1, generator=gen).bfloat16()
    weights = torch.empty(rows, 9, device=device)
    ids = torch.empty_like(weights, dtype=torch.int32)
    positions = torch.empty_like(ids)
    infini.ops.topk_softmax_shared_route(
        x.to(device), None, None, shared.to(device), True, 256,
        weights, ids, positions, stream=get_stream(device),
        implementation_index=implementation_index,
    )
    values = x.float().topk(8).values
    torch.testing.assert_close(x.float().gather(1, ids.cpu()[:, :8].long()), values)
    torch.testing.assert_close(weights.cpu()[:, :8], values.softmax(1))
    torch.testing.assert_close(weights.cpu()[:, 8:], shared.float().sigmoid())
    assert (ids.cpu()[:, 8] == 256).all()
    expected = torch.arange(rows * 9, dtype=torch.int32).view(9, rows).T
    torch.testing.assert_close(positions.cpu(), expected)
