import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("width", [32, 256])
def test_mxfp8_embedding(device, implementation_index, width):
    ids = torch.tensor([-1, 10, 11, 12, 13, 14, 11], device=device)
    table = torch.arange(3 * width).reshape(3, width).to(torch.uint8)
    table[table % 128 == 127] = 126
    scales = torch.randint(120, 131, (3, width // 32), dtype=torch.uint8)
    out = torch.empty(len(ids), width, device=device, dtype=torch.bfloat16)
    infini.ops.mxfp8_embedding(
        ids,
        table.to(device),
        scales.to(device),
        11,
        out,
        stream=get_stream(ids.device),
        implementation_index=implementation_index,
    )
    dense = table.view(torch.float8_e4m3fn).float() * torch.exp2(
        scales.float() - 127
    ).repeat_interleave(32, 1)
    expected = torch.zeros_like(out, device="cpu")
    expected[2:5] = dense.bfloat16()
    expected[-1] = expected[2]
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
