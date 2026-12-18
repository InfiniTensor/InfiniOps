import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize(
    "width,block,k", [(7, 4, 9), (273, 3, 17), (513, 8, 3), (16393, 8, 2048)]
)
def test_ragged_block_topk(device, implementation_index, width, block, k):
    lengths = torch.tensor([0, 1, width // 2, width - 1, width], dtype=torch.int32)
    scores = torch.randn((len(lengths), width)).round()
    scores[2] = -float("inf")
    scores[3, ::5] = -float("inf")
    scores[4, -block:] = -100
    x = scores.to(device)
    lens = lengths.to(device)

    def run(x, blocks, publish, count):
        out = torch.empty((len(lengths), count), dtype=torch.int32, device=device)
        infini.ops.ragged_block_topk(
            x,
            lens,
            blocks,
            block,
            publish,
            out,
            stream=get_stream(x.device),
            implementation_index=implementation_index,
        )
        return out.cpu()

    def top(values, count):
        indices = values.argsort(descending=True, stable=True)[:count]
        live = indices[values[indices] > -float("inf")].sort().values
        return torch.nn.functional.pad(live, (0, count - len(live)), value=-1).int()

    direct = run(x, None, False, k)
    chosen = run(x, None, True, k)
    idx = chosen.clamp_min(0).long()[:, :, None] * block + torch.arange(block)
    compact = scores.gather(1, idx.flatten(1).clamp_max(width - 1)).to(device)
    sparse = run(compact, chosen.to(device), False, k)
    for r, n in enumerate(lengths.tolist()):
        vals = scores[r, :n]
        torch.testing.assert_close(direct[r], top(vals, k))
        blocks = (
            torch.nn.functional.pad(vals, (0, -n % block), value=-float("inf"))
            .reshape(-1, block)
            .amax(1)
        )
        if n:
            blocks[-1] = float("inf")
        expected = top(blocks, k)
        torch.testing.assert_close(chosen[r], expected)
        masked = vals.clone()
        keep = torch.zeros_like(blocks, dtype=torch.bool)
        keep[expected[expected >= 0].long()] = True
        masked[~keep.repeat_interleave(block)[:n]] = -float("inf")
        torch.testing.assert_close(sparse[r], top(masked, k))
