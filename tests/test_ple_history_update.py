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
