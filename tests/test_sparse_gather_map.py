import infini.ops
import torch
from tests.utils import get_stream


def test_sparse_gather_map(device, implementation_index):
    def ints(x):
        return torch.tensor(x, dtype=torch.int32, device=device)

    local = ints([[[3, 1]], [[2, -1]], [[-1, -1]]])
    selected = ints([[0, 2, 3, -1], [1, 2, 3, 4], [0, -1, -1, -1]])
    physical = torch.empty(12, dtype=torch.int32, device=device)
    joint = torch.empty((3, 1, 6), dtype=torch.int32, device=device)
    infini.ops.sparse_gather_map(
        local,
        selected,
        ints([[2, 0], [1, -1]]),
        ints([0, 1, -1]),
        ints([3, 4, 0]),
        2,
        6,
        4,
        physical,
        joint,
        stream=get_stream(local.device),
        implementation_index=implementation_index,
    )
    assert physical.tolist() == [4, 0, -1, -1, 3, -1, -1, -1, -1, -1, -1, -1]
    assert joint.tolist() == [
        [[3, 1, 4, 5, -1, -1]],
        [[2, -1, 8, -1, -1, -1]],
        [[-1] * 6],
    ]
