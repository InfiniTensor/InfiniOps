import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("group,width", [(16, 48), (16, 512), (32, 128), (32, 288)])
def test_unpack_fp4_rows(device, implementation_index, group, width):
    packed = torch.empty(
        (2, width // 2 + width // group), dtype=torch.uint8, device=device
    )
    packed[:, : width // 2] = torch.tensor(
        [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE],
        device=device,
        dtype=torch.uint8,
    ).repeat(width // 16)
    packed[0, width // 2 :] = 48 if group == 16 else 126
    packed[1, width // 2 :] = 64 if group == 16 else 128
    ids = torch.tensor([-1, 1, 0, 2, 1], dtype=torch.int32, device=device)
    out = torch.empty((5, width), device=device, dtype=torch.bfloat16)
    infini.ops.unpack_fp4_rows(
        packed,
        ids,
        group,
        out,
        stream=get_stream(out.device),
        implementation_index=implementation_index,
    )
    base = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=out.dtype, device=device)
    row = torch.cat((base, -base)).repeat(width // 16)
    expected = (
        torch.tensor([0, 2, 0.5, 0, 2], device=device, dtype=out.dtype)[:, None] * row
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
