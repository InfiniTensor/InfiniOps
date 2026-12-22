import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize(
    "rows,topk,width",
    [
        (1, 1, 128),
        (4, 3, 512),
        (16, 6, 4096),
        (32, 6, 4096),
        (97, 32, 1024),
        (511, 6, 4096),
    ],
)
def test_moe_unpermute_add(device, rows, topk, width):
    ops = getattr(infini.ops, "_deepseek_v4", None)
    if device != "mlu" or not hasattr(ops, "moe_unpermute_add"):
        pytest.skip("requires the Cambricon weighted expert reduction")
    generator = torch.Generator().manual_seed(329 + rows)
    routes = torch.randn(
        rows * topk, width, dtype=torch.bfloat16, generator=generator
    ).to(device)
    shared = torch.randn(rows, width, dtype=torch.bfloat16, generator=generator).to(
        device
    )
    row_map = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    result, reduced, expected = (torch.empty_like(shared) for _ in range(3))

    def run():
        ops.moe_unpermute_add(
            routes, row_map, shared, result, stream=get_stream(shared.device)
        )

    run()
    graph = torch.mlu.MLUGraph()
    with torch.mlu.graph(graph):
        run()
    for probability in [0.0, 0.125, 1.0]:
        choices = (
            torch.randperm(rows * topk, generator=generator).int().view(rows, topk)
        )
        choices[torch.rand(rows, topk, generator=generator) >= probability] = -1
        row_map.copy_(choices)
        graph.replay()
        stream = get_stream(shared.device)
        ops.moe_unpermute(routes, None, row_map, None, reduced, stream=stream)
        infini.ops.add(reduced, shared, 1.0, expected, stream=stream)
        assert torch.equal(result.cpu(), expected.cpu())
