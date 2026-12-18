import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("width", [17, 128, 512, 1025])
@pytest.mark.parametrize("length", [1, 2, 7, 257])
def test_gated_pair_pool(device, implementation_index, width, length):
    # Request 2 both consumes and replaces the same carry when length is even.
    runs = [(2, 1, length), (0, 0, 3), (3, 128, 2)]
    slots, positions = [], []
    for slot, start, count in runs:
        slots.extend([slot] * count)
        positions.extend(range(start, start + count))
    ids = torch.tensor(slots + [-1], device=device, dtype=torch.int32)
    pos = torch.tensor(positions + [0], device=device, dtype=torch.int32)
    values = torch.randn((len(ids), width), device=device, dtype=torch.float32)
    gates = torch.randn_like(values) * 50
    state = torch.randn((4, 2, width), device=device, dtype=torch.float32)
    expected = state.clone()
    reference = torch.zeros_like(values)
    for i, (slot, p) in enumerate(zip(slots, positions)):
        if p % 2:
            x = torch.stack((expected[slot, 0], values[i]))
            w = torch.stack((expected[slot, 1], gates[i]))
            reference[i] = (w.softmax(0) * x).sum(0)
        else:
            expected[slot, 0] = values[i]
            expected[slot, 1] = gates[i]
    # Only incomplete pairs need saving.
    for slot, start, count in runs:
        if (start + count) % 2 == 0:
            expected[slot] = state[slot]
    out = torch.full_like(values, float("nan"))
    infini.ops.gated_pair_pool(
        values,
        gates,
        ids,
        pos,
        state,
        out,
        stream=get_stream(values.device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out, reference, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(state, expected, rtol=0, atol=0)
