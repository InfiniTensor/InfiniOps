import infini.ops
import pytest
import torch
from tests.utils import get_stream


def reference(x, bits):
    groups = x.float().reshape(-1, 32)
    peak = groups.abs().amax(1, keepdim=True)
    limit = 448 if bits == 8 else 6
    floor = 1e-4 if bits == 8 else 6 * 2.0**-126
    scale = torch.exp2(torch.ceil(torch.log2(peak.clamp_min(floor) / limit)))
    if bits == 8:
        result = (groups / scale).to(torch.float8_e4m3fn).float()
    else:
        values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        # Put the even codes first to break equidistant ties.
        codes = torch.cat([values[::2], values[1::2]])
        nearest = (
            (groups.abs().unsqueeze(-1) / scale.unsqueeze(-1) - codes).abs().argmin(-1)
        )
        result = groups.sign() * codes[nearest]
    return (result * scale).reshape_as(x).to(x.dtype)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("shape", [(1, 32), (7, 128), (3, 5120)])
def test_block_fake_quant(device, implementation_index, bits, shape):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(7)).bfloat16()
    x[0, :10] = torch.tensor(
        [0, 0.25, -0.75, 1.25, 1.75, -2.5, 3.5, 5, 6, -6]
        if bits == 4
        else [0, 448, -448, 1.0625, -1.1875, 2**-10, 3 * 2**-10, 2**-9, -(2**-6), 240]
    )
    if shape[1] > 32:
        x[0, 32:64].zero_()
        x[0, 64:96] *= 1e-6
    expected = reference(x, bits)
    src = x.to(device)
    for out in (torch.empty_like(src), src):
        infini.ops.block_fake_quant(
            src,
            bits,
            out,
            stream=get_stream(src.device),
            implementation_index=implementation_index,
        )
        assert torch.equal(out.cpu(), expected)
