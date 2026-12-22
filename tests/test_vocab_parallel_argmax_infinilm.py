import infini.ops
import torch

from tests.utils import get_stream


def test_vocab_parallel_argmax_infinilm(device, implementation_index):
    # Simulate two contiguous shards with a negative maximum, a tie and a NaN.
    logits = torch.tensor(
        [[-4.0, -3.0, -2.0, -1.0], [0.0, 2.0, 2.0, 0.0], [3.0, 1.0, float("nan"), 2.0]]
    )
    pairs = torch.empty(3, 2, 2, device=device)
    out = torch.empty(3, dtype=torch.int64, device=device)
    kwargs = dict(
        stream=get_stream(out.device), implementation_index=implementation_index
    )
    total = torch.zeros_like(pairs)

    for rank, shard in enumerate(logits.chunk(2, dim=1)):
        infini.ops._deepseek_v4.vocab_parallel_argmax_infinilm(
            shard.contiguous().to(device),
            shard.argmax(1).to(device),
            rank,
            pairs,
            **kwargs,
        )
        total.add_(pairs)

    infini.ops._deepseek_v4.vocab_parallel_argmax_infinilm(total, 2, out, **kwargs)
    torch.testing.assert_close(out.cpu(), logits.argmax(1))
