import infini.ops as ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.skipif(not hasattr(ops, "BuildQsaMetadata"), reason="QSA not built")
def test_build_qsa_metadata(device, implementation_index):
    if device != "cuda" or not ops.BuildQsaMetadata.active_implementation_indices(device):
        pytest.skip("requires QSA metadata support")
    i32 = dict(device=device, dtype=torch.int32)
    starts = torch.tensor([0, 3, 5], **i32)
    lengths = torch.tensor([258, 4], **i32)
    table = torch.tensor([[3, 1], [2, 0]], **i32)
    owners, visible = (torch.empty(5, **i32) for _ in range(2))
    logical, compressed, slots = (
        torch.empty(5, device=device, dtype=torch.int64) for _ in range(3)
    )
    state = torch.empty(2, 1, **i32)
    work = torch.empty(5, 2, **i32)
    pages = torch.empty_like(table)

    def run():
        ops.build_qsa_metadata(
            starts, lengths, table, 256, owners, logical, visible, compressed,
            slots, state, work, pages, stream=get_stream(device),
            implementation_index=implementation_index,
        )

    run()
    assert owners.tolist() == [0, 0, 0, 1, 1]
    assert logical.tolist() == [255, 256, 257, 2, 3]
    assert visible.tolist() == [64, 64, 64, 0, 1]
    assert compressed.tolist() == [255, -1, -1, -1, 128]
    assert slots.tolist() == [15, 4, 5, 10, 11]
    assert state.tolist() == [[3], [2]]
    assert work.tolist() == [[0, 0], [0, 1], [-1, -1], [1, 0], [-1, -1]]
    assert pages.equal(table)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    lengths.copy_(torch.tensor([4, 258], **i32))
    table.copy_(table.flip(0))
    graph.replay()
    assert logical.tolist() == [1, 2, 3, 256, 257]
    assert compressed.tolist() == [-1, -1, 128, -1, -1]
    assert state.tolist() == [[2], [1]]
    assert pages.equal(table)
