import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_ngram_hash(device, implementation_index, dtype):
    vocab = torch.arange(42, dtype=torch.int32) // 2
    mult = torch.tensor([[11, 21, 13, 5], [13, 9, 27, 17]])
    primes = torch.arange(11, 23).reshape(2, 3, 2)
    offsets = primes.flatten(1).cumsum(1).reshape_as(primes) - primes
    history = torch.full((2, 3), -1, device=device, dtype=torch.int32)
    active = [[], []]
    # Reorder live slots across calls, append chunks and reset reused slot 1.
    for runs in [
        [(0, [1, 5, 8]), (1, [22])],
        [(1, [9, 13]), (0, [4]), (-1, [0])],
        [(1, [11]), (0, [18, 6, 20, 1])],
    ]:
        if runs[0] == (1, [11]):
            active[1].clear()
        tokens, slots, positions, contexts = [], [], [], []
        for slot, chunk in runs:
            for token in chunk:
                tokens.append(token)
                slots.append(slot)
                if slot < 0:
                    positions.append(-1)
                    contexts.append([2] * 4)
                    continue
                positions.append(len(active[slot]))
                active[slot].append(token)
                contexts.append((active[slot][::-1] + [2] * 4)[:4])
        t = torch.tensor(tokens, device=device, dtype=dtype)
        slot_ids = torch.tensor(slots, device=device, dtype=torch.int32)
        ctx = history.new_empty(len(t), 4)
        out = mult.new_empty((2, len(t), 6), device=device)
        infini.ops.ngram_hash(
            t,
            slot_ids,
            torch.tensor(positions, device=device, dtype=torch.int32),
            vocab.to(device),
            mult.to(device),
            primes.to(device),
            offsets.to(device),
            2,
            history,
            ctx,
            out,
            stream=get_stream(t.device),
            implementation_index=implementation_index,
        )
        expected = vocab[torch.tensor(contexts)]
        torch.testing.assert_close(ctx.cpu(), expected)
        products = expected[None] * mult[:, None]
        acc = products[..., 0]
        for i in range(3):
            acc = acc ^ products[..., i + 1]
            ids = acc[..., None] % primes[:, None, i] + offsets[:, None, i]
            ids[:, torch.tensor(slots) < 0] = -1
            torch.testing.assert_close(out[:, :, 2 * i : 2 * i + 2].cpu(), ids)
        torch.testing.assert_close(
            history.cpu(),
            vocab[torch.tensor([(s[::-1] + [2] * 3)[:3] for s in active])],
        )
