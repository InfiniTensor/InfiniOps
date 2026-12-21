import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("heads,dim", [(3, 32), (32, 128)])
@pytest.mark.parametrize("compact", [False, True])
def test_paged_index_scores(device, implementation_index, heads, dim, compact):
    # Signed integer inputs and unit key scales keep all dot products exact.
    def ints(x):
        return torch.tensor(x, dtype=torch.int32, device=device)

    pages = ints([[2, 0], [1, -1]])
    req = ints([1, 0, 0, -1])
    lengths = ints([5, 4, 6, 0])
    q = (torch.arange(4 * heads * dim).view(4, heads, dim) % 5 - 2).to(
        device=device, dtype=torch.bfloat16
    )
    w = (torch.arange(4 * heads).view(4, heads) % 3 - 1).to(
        device=device, dtype=q.dtype
    )
    keys = torch.full((9, dim // 32 * 17), 127, dtype=torch.uint8, device=device)
    keys[:, : dim // 2] = (
        torch.arange(9, device=device).remainder(5).to(torch.uint8)[:, None] * 17
    )
    blocks = ints([[1, 0, -1], [1, 0, 2], [2, 0, 1], [0, 1, 2]]) if compact else None
    scores = torch.empty((4, 6), dtype=torch.float32, device=device)
    infini.ops.paged_index_scores(
        q,
        w,
        keys,
        pages,
        req,
        lengths,
        blocks,
        3,
        2,
        scores,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )
    expected = torch.full_like(scores.cpu(), -torch.inf)
    for row, order in enumerate(
        [[3, 4, 5, -1, -1, -1], [6, 7, 8, 0, -1, -1], [6, 7, 8, 0, 1, 2], [-1] * 6]
    ):
        for j in range(6):
            p = int(blocks[row, j // 2]) * 2 + j % 2 if compact else j
            k = order[p] if p >= 0 else -1
            if k >= 0:
                dots = (q[row].float().sum(-1) * (0.5 * (k % 5))).bfloat16()
                expected[row, j] = (dots.relu() * w[row]).sum().item()
    torch.testing.assert_close(scores.cpu(), expected, rtol=0, atol=0)
