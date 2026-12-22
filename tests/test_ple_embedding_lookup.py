from tests.contract_checks import check_in_child
import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "PleEmbeddingLookup"):
    pytest.skip(
        "`PleEmbeddingLookup` is not available on this platform",
        allow_module_level=True,
    )


def test_ple_embedding_lookup(device, implementation_index):
    x = torch.tensor([[0, 3, 5], [6, 8, 9]], dtype=torch.int64, device=device)
    shards = [
        (torch.randn(3, 8, device=device) * 0.2).bfloat16(),
        (torch.randn(3, 8, device=device) * 0.2).bfloat16(),
    ]
    out = (torch.randn(2, 24, device=device) * 0.2).bfloat16()
    for local in (shards, list(reversed(shards))):
        infini.ops.ple_embedding_lookup(
            x,
            local,
            3,
            1,
            out,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
        zero = torch.zeros_like(shards[0])
        torch.testing.assert_close(out, torch.cat([zero, *local, zero])[x].flatten(1))


@pytest.mark.parametrize(
    "bad", ["empty", "dtype", "rows", "width", "strides", "device"]
)
def test_rejects_invalid_shards(request, bad, device, implementation_index):
    w = (torch.randn(3, 8, device=device) * 0.2).bfloat16()
    shards = {
        "empty": [],
        "dtype": [w.float()],
        "rows": [w[:2]],
        "width": [(torch.randn(3, 4, device=device) * 0.2).bfloat16()],
        "strides": [(torch.randn(8, 3, device=device) * 0.2).bfloat16().T],
        "device": [w.cpu()],
    }
    if check_in_child(request, "PleEmbeddingLookup|device"):
        infini.ops.ple_embedding_lookup(
            torch.tensor([[1]], dtype=torch.int64, device=device),
            shards[bad],
            3,
            0,
            (torch.randn(1, 8, device=device) * 0.2).bfloat16(),
            stream=get_stream(device),
            implementation_index=implementation_index,
        )


def test_graph_replay(device, implementation_index):
    if device != "cuda":
        pytest.skip("requires CUDA Graph support")
    # Use the unsharded Qwen4 shard count with small test weights.
    shards = [(torch.randn(2, 8, device=device) * 0.2).bfloat16() for _ in range(128)]
    index = torch.tensor([[0, 255]], dtype=torch.int64, device=device)
    output = (torch.randn(1, 16, device=device) * 0.2).bfloat16()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        infini.ops.ple_embedding_lookup(
            index,
            shards,
            2,
            0,
            output,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        infini.ops.ple_embedding_lookup(
            index,
            shards,
            2,
            0,
            output,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
    for row in (0, 1):
        index.copy_(torch.tensor([[row, 254 + row]], dtype=torch.int64, device=device))
        shards[-1][row].fill_(row + 1)
        graph.replay()
        expected = torch.cat([shards[0][row], shards[-1][row]])
        torch.testing.assert_close(output[0], expected)
