import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("mode", ["random", "ties", "zeros", "special"])
def test_paged_indexer_topk_infinilm(count, mode, device, implementation_index):
    if torch.device(device).type != "musa":
        pytest.skip("Moore paged indexer")
    rng = torch.Generator().manual_seed(2018 + count)
    sizes = [0, 1, 511, 512, 513, 1024, 2047, 2048]
    b = len(sizes)
    offsets = (
        torch.randperm(b, generator=rng, dtype=torch.int32) * 2048
    ).repeat_interleave(2)
    lengths = torch.tensor(sizes, dtype=torch.int32).repeat_interleave(2)
    if count == 1:
        lengths[1::2] = 0
    x = torch.randn(2 * b, b * 2048, generator=rng)
    if mode == "ties":
        x.round_()
    elif mode == "zeros":
        x.zero_()
    elif mode == "special":
        for j, val in enumerate([float("inf"), float("-inf"), float("nan"), -0.0, 0.0]):
            x[:, j::7] = val
    x = x.to(device)
    start = offsets.to(device)
    end = (offsets + lengths).to(device)
    stream = get_stream(x.device)
    logical = torch.empty((b * 2, 512), dtype=torch.int32, device=device)
    physical = torch.empty((b, count, 512), dtype=torch.int32, device=device)
    infini.ops._deepseek_v4.sparse_indexer_topk(
        x, start, end, 512, logical, stream=stream
    )
    infini.ops._deepseek_v4.paged_indexer_topk_infinilm(
        x,
        start,
        end,
        physical,
        stream=stream,
        implementation_index=implementation_index,
    )
    indices = logical.cpu()
    ref = torch.where(indices < 0, -1, indices + offsets[:, None])
    assert torch.equal(physical.cpu(), ref.view(b, 2, 512)[:, :count])

    # Invalid bounds must not leak a neighboring sequence or read out of bounds.
    bad_lo = torch.tensor([-1, 25, 0, 0] * (b // 2), dtype=torch.int32, device=device)
    bad_hi = torch.tensor(
        [0, 24, 2049, b * 2048 + 1] * (b // 2), dtype=torch.int32, device=device
    )
    physical.fill_(0)
    infini.ops._deepseek_v4.paged_indexer_topk_infinilm(
        x,
        bad_lo,
        bad_hi,
        physical,
        stream=stream,
        implementation_index=implementation_index,
    )
    assert (physical.cpu() == -1).all()
