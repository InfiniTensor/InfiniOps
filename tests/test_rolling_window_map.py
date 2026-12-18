import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("width,capacity", [(1, 1), (17, 19), (128, 256), (513, 513)])
@pytest.mark.parametrize("idle", [False, True])
def test_rolling_window_map(device, implementation_index, width, capacity, idle):
    runs = (
        []
        if idle
        else [
            (2, capacity + 2, 1, 0, capacity),
            (0, 0, capacity * 2 + 1, 1, 0),
            (1, 3, 2, capacity * 2 + 2, 2),
        ]
    )
    descriptors = torch.tensor(
        runs + [(0,) * 5] * (4 - len(runs)), device=device, dtype=torch.int32
    )
    rows = capacity * 2 + 6
    hist = 4 * width
    expected = [
        torch.full(shape, -1, dtype=torch.int32)
        for shape in [(rows, 1, width), (hist,), (rows,), (rows,), (rows,)]
    ]
    indices, history, commits, slots, pos = expected
    pos.zero_()
    for g, (slot, start, count, offset, floor) in enumerate(runs):
        for j in range(width):
            p = start - width + j
            if p >= floor:
                history[g * width + j] = slot * capacity + p % capacity
        for i in range(count):
            row = offset + i
            p = start + i
            slots[row], pos[row] = slot, p
            if i + capacity >= count:
                commits[row] = slot * capacity + p % capacity
            back = torch.arange(min(width, p - floor + 1))
            indices[row, 0, : len(back)] = torch.where(
                back <= i, hist + row - back, (g + 1) * width + i - back
            )
    actual = [torch.empty_like(a, device=device) for a in expected]
    infini.ops.rolling_window_map(
        descriptors,
        capacity,
        *actual,
        stream=get_stream(descriptors.device),
        implementation_index=implementation_index,
    )
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a.cpu(), b)
