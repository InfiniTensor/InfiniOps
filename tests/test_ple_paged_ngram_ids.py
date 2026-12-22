from tests.contract_checks import check_in_child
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
    multipliers = torch.tensor([1, 3, 5], dtype=torch.int64, device=device)
    sizes = torch.tensor([17, 23], dtype=torch.int64, device=device)
    offsets = torch.tensor([0, 17], dtype=torch.int64, device=device)

    def run():
        infini.ops.ple_paged_ngram_ids(
            x,
            history,
            start,
            multipliers,
            sizes,
            offsets,
            2,
            0,
            3,
            1,
            out,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )

    run()
    if device == "cuda" and torch.version.cuda:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        out.fill_(-1)
        graph.replay()
    expected = []
    for a, b, c in [(0, 8, 7), (4, 0, 0), (9, 6, 5), (1, 9, 6)]:
        expected.append([(a ^ (3 * b)) % 17, 17 + (a ^ (3 * b) ^ (5 * c)) % 23])
    torch.testing.assert_close(
        out, torch.tensor(expected, dtype=torch.int64, device=device)
    )

    sizes.copy_(torch.tensor([0, -1], device=device))
    run()
    torch.testing.assert_close(out, torch.full_like(out, -1))


@pytest.mark.parametrize(
    "ngram,heads,sequence", [(1, 1, 2), (9, 1, 2), (3, 0, 2), (3, 1, 0)]
)
def test_invalid_ngram_limits(
    request, device, implementation_index, ngram, heads, sequence
):
    data = torch.ones(4, dtype=torch.int64, device=device)
    if check_in_child(request, "ngram"):
        infini.ops.ple_paged_ngram_ids(
            data,
            data.view(2, 2),
            data[:2],
            data,
            data[:2],
            data[:2],
            sequence,
            0,
            ngram,
            heads,
            torch.empty((4, 2), dtype=torch.int64, device=device),
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
