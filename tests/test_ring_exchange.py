import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("width", [1, 17, 128, 512, 1032])
@pytest.mark.parametrize("offset", [0, 1])
def test_ring_exchange(device, implementation_index, width, offset):
    def make(n):
        return torch.randn(n * width + offset, device=device, dtype=torch.bfloat16)[
            offset:
        ].view(n, 1, width)

    cache = make(6)
    scratch = make(10)
    history = torch.tensor([3, 2, -1, 1, 2, 8], dtype=torch.int32, device=device)
    commits = torch.tensor([2, -1, 1, 3], dtype=torch.int32, device=device)
    before = cache.clone()
    current = scratch[6:].clone()
    infini.ops.ring_exchange(
        history,
        commits,
        cache,
        scratch,
        stream=get_stream(cache.device),
        implementation_index=implementation_index,
    )
    expected = before[[3, 2, 0, 1, 2, 0]]
    expected[[2, 5]] = 0
    before[[2, 1, 3]] = current[[0, 2, 3]]
    torch.testing.assert_close(scratch[:6], expected, rtol=0, atol=0)
    torch.testing.assert_close(scratch[6:], current, rtol=0, atol=0)
    torch.testing.assert_close(cache, before, rtol=0, atol=0)
