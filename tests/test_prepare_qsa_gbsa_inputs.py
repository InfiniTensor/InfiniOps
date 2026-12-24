import pytest
import torch

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "PrepareQsaGbsaInputs"):
    pytest.skip("QSA GBSA input preparation unavailable", allow_module_level=True)


@pytest.mark.parametrize("by_request", [True, False])
@pytest.mark.parametrize("sort", [True, False])
def test_prepare_qsa_gbsa_inputs(device, implementation_index, by_request, sort):
    compact = torch.full((3, 515), -1, dtype=torch.int32)
    compact[:, :4] = torch.tensor([2, -1, 0, 1])
    compact[0, 512] = 12
    compact[1, 512:514] = torch.tensor([4, 5])
    pos = torch.tensor([15, 8, 17])
    lengths = torch.tensor([16, 18], dtype=torch.int32)
    ids = torch.tensor([0, 0, -1], dtype=torch.int32)
    table = torch.tensor([[1, 2], [5, 6]], dtype=torch.int32)
    starts = torch.tensor([0, 2, 3])
    indices = torch.empty((2, 3, 512), dtype=torch.int32, device=device)
    counts = torch.empty((2, 3), dtype=torch.int32, device=device)
    n = 2 if by_request else 3
    visible = torch.empty(n, dtype=torch.int32, device=device)
    cu = torch.empty(n + 1, dtype=torch.int64, device=device)
    rows = torch.empty((n, 2), dtype=torch.int32, device=device)
    infini.ops.prepare_qsa_gbsa_inputs(
        compact.to(device), pos.to(device), lengths.to(device), ids.to(device),
        table.to(device), 2, starts.to(device) if by_request else None, sort,
        indices, counts, visible, cu, rows,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    expected = torch.full_like(indices, -1, device="cpu")
    expected[:, [0, 2], :3] = torch.tensor([0, 1, 2] if sort else [2, 0, 1], dtype=torch.int32)
    expected[:, 1, 0] = 0
    if not sort:
        expected[:, 1, 1] = 2
        expected[:, 1, 3] = 1
    torch.testing.assert_close(indices.cpu(), expected)
    assert counts.cpu().tolist() == [[3, 1, 3]] * 2
    assert visible.cpu().tolist() == ([16, 18] if by_request else [13, 6, 16])
    assert cu.cpu().tolist() == ([0, 2, 3] if by_request else [0, 1, 2, 3])
    torch.testing.assert_close(rows.cpu(), table if by_request else table[ids])
