import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize(
    "rows,topk,first",
    [
        (1, 1, 0),
        (7, 3, 32),
        (16, 6, 0),
        (17, 6, 64),
        (32, 6, 224),
        (65, 7, 32),
        (64, 32, 96),
        (256, 8, 0),
    ],
)
def test_moe_permute_quant(device, rows, topk, first):
    ops = getattr(infini.ops, "_deepseek_v4", None)
    if device != "mlu" or not hasattr(ops, "moe_permute_quant"):
        pytest.skip("requires the Cambricon fused expert permutation")
    rng = torch.Generator().manual_seed(921 + rows)
    inputs = torch.randn(rows, 4096, generator=rng, dtype=torch.bfloat16)
    inputs[0].zero_()
    x = inputs.to(device)
    ids = torch.empty(rows, topk, device=device, dtype=torch.int32)
    weights = torch.rand(rows, topk, generator=rng).to(device)
    pairs = rows * topk
    packed = torch.empty(pairs, 4096, dtype=torch.int8, device=device)
    scale = torch.empty(pairs, dtype=torch.float32, device=device)
    offsets = torch.empty(33, dtype=torch.int32, device=device)
    row_map = torch.empty_like(ids)
    routed = torch.empty(pairs, dtype=torch.bfloat16, device=device)

    def run():
        ops.moe_permute_quant(
            x,
            ids,
            weights,
            first,
            packed,
            scale,
            offsets,
            row_map,
            routed,
            stream=get_stream(x.device),
        )

    # Replay with changing expert choices and a fixed allocation.
    ids.fill_(-1)
    run()
    graph = torch.mlu.MLUGraph()
    with torch.mlu.graph(graph):
        run()
    for lo, hi in [(0, 256), (-10, 0), (first, first + 32), (first, first + 1)]:
        choices = torch.randint(lo, hi, (rows, topk), generator=rng, dtype=torch.int32)
        ids.copy_(choices)
        graph.replay()
        local = choices.flatten() - first
        kept = ((local >= 0) & (local < 32)).nonzero().flatten()
        order = kept[torch.argsort(local[kept], stable=True)]
        expected = torch.full((pairs,), -1, dtype=torch.int32)
        expected[order] = torch.arange(len(order), dtype=torch.int32)
        lengths = torch.bincount(local[kept], minlength=32)
        assert offsets.cpu().tolist() == [0] + lengths.cumsum(0).tolist()
        assert torch.equal(row_map.cpu().flatten(), expected)
        n = len(order)
        if not n:
            continue
        assert torch.equal(routed[:n].cpu(), weights.cpu().flatten()[order].bfloat16())
        selected = inputs[order // topk].to(device)
        ref_packed = torch.empty_like(packed[:n])
        ref_scale = torch.empty_like(scale[:n])
        ops.smooth_quant_int8(
            selected,
            None,
            None,
            None,
            None,
            ref_packed,
            ref_scale,
            stream=get_stream(x.device),
        )
        assert torch.equal(packed[:n].cpu(), ref_packed.cpu())
        assert torch.equal(scale[:n].cpu(), ref_scale.cpu())
