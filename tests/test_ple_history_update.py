import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "PleHistoryUpdate"):
    pytest.skip(
        "`PleHistoryUpdate` is not available on this platform", allow_module_level=True
    )


def test_ple_history_update(device, implementation_index):
    history = torch.tensor(
        [[0, 0], [7, 8], [5, 6], [0, 0]], dtype=torch.int64, device=device
    )
    start = torch.tensor([1, 2], dtype=torch.int32, device=device)
    end = torch.tensor([3, 2], dtype=torch.int32, device=device)
    x = torch.tensor([0, 4, 9, 1], dtype=torch.int64, device=device)
    infini.ops.ple_history_update(
        history,
        x,
        start,
        end,
        2,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(
        history,
        torch.tensor(
            [[0, 0], [7, 8], [9, 1], [0, 4]], dtype=torch.int64, device=device
        ),
    )


def test_history_replay_updates_indices(device, implementation_index):
    if device != "cuda" or not torch.version.cuda:
        pytest.skip("CUDA graph replay requires NVIDIA")
    history = torch.arange(8, device=device, dtype=torch.int64).view(4, 2)
    ids = torch.tensor([42], device=device, dtype=torch.int64)
    start = torch.tensor([1], device=device, dtype=torch.int32)
    end = torch.tensor([3], device=device, dtype=torch.int32)

    def run():
        infini.ops.ple_history_update(
            history,
            ids,
            start,
            end,
            1,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for src, dst in [(2, 2), (1, 3), (-1, 0), (0, 4)]:
        start.fill_(src)
        end.fill_(dst)
        expected = history.clone()
        if src >= 0 and dst < 4:
            expected[dst, 0] = history[src, 1]
            expected[dst, 1] = ids[0]
        graph.replay()
        torch.testing.assert_close(history, expected)
