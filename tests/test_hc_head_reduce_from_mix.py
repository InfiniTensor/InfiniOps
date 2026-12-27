import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_hc_head_reduce_from_mix(device, dtype):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "hc_head_reduce_from_mix"
    ):
        pytest.skip("requires the Cambricon DeepSeek V4 MHC head operator")
    epsilon = 1e-6
    x = torch.randn(3, 5, 4, 4096, dtype=dtype)
    mixes = torch.randn(3, 5, 4, dtype=torch.bfloat16)
    base = torch.randn(4)
    scale = torch.tensor([0.375])
    out = torch.empty(3, 5, 4096, dtype=dtype, device=device)
    infini.ops._deepseek_v4.hc_head_reduce_from_mix(
        x.to(device),
        mixes.to(device),
        base.to(device),
        scale.to(device),
        epsilon,
        out,
        stream=get_stream(out.device),
    )

    weights = (torch.sigmoid(mixes.float() * scale + base) + epsilon).to(dtype)
    expected = (weights.float()[..., None] * x.float()).sum(dim=2).to(dtype)
    atol = 0.003 if dtype == torch.float32 else 0.016
    torch.testing.assert_close(out.cpu(), expected, atol=atol, rtol=0.02)
