import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("group,width", [(16, 16), (16, 512), (32, 128), (32, 288)])
def test_pack_fp4_rows(device, implementation_index, group, width):
    # Peak 6 keeps the scale one. Exercise all exact codes and halfway points.
    v = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -6],
        dtype=torch.bfloat16,
        device=device,
    )
    x = v.repeat(3, width // 16)
    x[2] = 0
    dest = torch.tensor([2, -1, 0], dtype=torch.int32, device=device)
    packed = torch.full(
        (3, width // 2 + width // group), 99, dtype=torch.uint8, device=device
    )
    infini.ops.pack_fp4_rows(
        x,
        dest,
        group,
        packed,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )
    expected = torch.tensor(
        [0x10, 0x32, 0x54, 0x76, 0x20, 0x42, 0x64, 0xF6],
        device=device,
        dtype=torch.uint8,
    )
    assert torch.equal(packed[2, : width // 2], expected.repeat(width // 16))
    assert (packed[2, width // 2 :] == (56 if group == 16 else 127)).all()
    assert (packed[1] == 99).all()
    assert (packed[0, : width // 2] == 0).all() and (packed[0, width // 2 :] == 1).all()
