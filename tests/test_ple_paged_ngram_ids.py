import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "PlePagedNgramIds"):
    pytest.skip(
        "`PlePagedNgramIds` is not available on this platform", allow_module_level=True
    )


def test_ple_paged_ngram_ids(device, implementation_index):
    history = torch.tensor(
        [[0, 0], [7, 8], [5, 6], [0, 0]], dtype=torch.int64, device=device
    )
    start = torch.tensor([1, 2], dtype=torch.int32, device=device)
    x = torch.tensor([0, 4, 9, 1], dtype=torch.int64, device=device)
    out = torch.tensor([[0, 0]] * 4, dtype=torch.int64, device=device)
    infini.ops.ple_paged_ngram_ids(
        x,
        history,
        start,
        torch.tensor([1, 3, 5], dtype=torch.int64, device=device),
        torch.tensor([17, 23], dtype=torch.int64, device=device),
        torch.tensor([0, 17], dtype=torch.int64, device=device),
        2,
        0,
        3,
        1,
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    expected = []
    for a, b, c in [(0, 8, 7), (4, 0, 0), (9, 6, 5), (1, 9, 6)]:
        expected.append([(a ^ (3 * b)) % 17, 17 + (a ^ (3 * b) ^ (5 * c)) % 23])
    torch.testing.assert_close(
        out, torch.tensor(expected, dtype=torch.int64, device=device)
    )
