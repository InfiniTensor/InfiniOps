import pytest
import torch

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "PrepareQsaVisibleLengths"):
    pytest.skip("PrepareQsaVisibleLengths unavailable", allow_module_level=True)


@pytest.mark.parametrize("rows", [0, 7, 257, 4096])
def test_prepare_qsa_visible_lengths(device, implementation_index, rows):
    pos = torch.arange(2 * (rows + 1), dtype=torch.int64) - 4
    lens = torch.tensor([10, 40, 513], dtype=torch.int32)
    ids = torch.arange(rows + 1, dtype=torch.int32) % 9 - 4
    out = torch.full((rows + 1,), -1, dtype=torch.int32, device=device)
    infini.ops.prepare_qsa_visible_lengths(
        pos.to(device)[::2], lens.to(device), ids.to(device), out, rows,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    expected = torch.full_like(ids, -1)
    for i in range(rows):
        j = ids[i].item()
        length = int(lens[j]) if -3 <= j < 3 else 0
        expected[i] = min(max(int(pos[2 * i]) + 1, 0), length)
    torch.testing.assert_close(out.cpu(), expected)
