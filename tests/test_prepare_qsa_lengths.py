import pytest
import torch

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "PrepareQsaLengths"):
    pytest.skip("PrepareQsaLengths unavailable", allow_module_level=True)


@pytest.mark.parametrize("n,rows,ratio", [(0, 0, 4), (3, 9, 4), (131, 233, 8)])
def test_prepare_qsa_lengths(device, implementation_index, n, rows, ratio):
    lengths = torch.arange(n + 2, dtype=torch.int32) * 7
    starts = torch.arange(n + 2, dtype=torch.int64) * 5
    full = torch.full_like(lengths, -1, device=device)
    tail = full.clone()
    cu = torch.full_like(starts, -1, device=device)
    infini.ops.prepare_qsa_lengths(
        lengths.to(device), starts.to(device), full, tail, cu, n, rows, ratio,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    expected = torch.full_like(lengths, -1)
    expected[:n] = lengths[:n] // ratio
    torch.testing.assert_close(full.cpu(), expected)
    expected[:n] = lengths[:n] % ratio
    torch.testing.assert_close(tail.cpu(), expected)
    bounds = torch.full_like(starts, -1)
    bounds[:n + 1] = starts[:n + 1].clamp_max(rows)
    torch.testing.assert_close(cu.cpu(), bounds)
