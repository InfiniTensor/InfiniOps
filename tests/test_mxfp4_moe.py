import infini.ops
import pytest
import torch
from tests.test_block_fake_quant import reference
from tests.utils import get_stream


@pytest.mark.parametrize("use_shared", [False, True])
@pytest.mark.parametrize("h,i", [(64, 32), (128, 96)])
def test_mxfp4_moe(device, implementation_index, h, i, use_shared):
    gen = torch.Generator().manual_seed(1234)
    x = reference(torch.randn((3, h), generator=gen).bfloat16(), 8)
    ids = torch.tensor([[0, 1], [2, 1], [3, 0]], dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.3, 0.7]])
    data = torch.randint(0, 256, (2, 3, h * i // 2), generator=gen, dtype=torch.uint8)
    scales = torch.randint(
        121, 126, (2, 3, h * i // 32), generator=gen, dtype=torch.uint8
    )
    shared = torch.randn((3, h * i), generator=gen).bfloat16() if use_shared else None
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    codes = torch.stack([data & 15, data >> 4], dim=-1).flatten(2)
    matrices = lut[codes.long()] * torch.exp2(scales.float() - 127).repeat_interleave(
        32, -1
    )
    expected = torch.zeros_like(x, dtype=torch.float32)
    for t, row in enumerate(x.float()):
        for r in range(2 + int(use_shared)):
            if r == 2:
                w, alpha = shared.float(), 1.0
            elif 1 <= ids[t, r] <= 2:
                w, alpha = matrices[ids[t, r] - 1], weights[t, r]
            else:
                continue
            g, u = [(part.view(i, h) @ row).bfloat16().float() for part in w[:2]]
            z = torch.nn.functional.silu(g.clamp_max(1.5)) * u.clamp(-1.5, 1.5) * alpha
            z = reference(z.bfloat16(), 8).float()
            expected[t] += (w[2].view(h, i) @ z).bfloat16().float()
    out = torch.empty_like(expected, device=device)
    scratch = torch.empty((3, 2 + int(use_shared), i), dtype=x.dtype, device=device)
    infini.ops.mxfp4_moe(
        x.to(device),
        ids.to(device),
        weights.to(device),
        data.to(device),
        scales.to(device),
        shared.to(device) if use_shared else None,
        1,
        1.5,
        scratch,
        out,
        stream=get_stream(out.device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out.cpu(), expected, atol=0.01, rtol=0.01)
