import torch
import pytest

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "TritonQsaRmsnormMrope"):
    pytest.skip("QSA RMSNorm MRoPE unavailable", allow_module_level=True)


def reference(x, w, cache, pos):
    data = x.float()
    norm = torch.rsqrt(data.square().mean(-1, keepdim=True) + 1e-6)
    y = (data * norm * (1 + w.float())).bfloat16()
    offset = torch.arange(32)
    axis = offset % 3
    axis[axis == 2] = torch.where(offset[axis == 2] < 30, 2, 0)
    indices = pos.clamp(0, cache.size(0) - 1)[axis].t().long()
    c = cache[indices, offset].float()[:, None]
    s = cache[indices, offset + 32].float()[:, None]
    a, b = y[..., :32].float(), y[..., 32:64].float()
    y[..., :32] = (a * c).bfloat16() - (b * s).bfloat16()
    y[..., 32:64] = (a * s).bfloat16() + (b * c).bfloat16()
    return y


@pytest.mark.parametrize("indexed", [False, True])
def test_triton_qsa_rmsnorm_mrope(device, implementation_index, indexed):
    rng = torch.Generator().manual_seed(136)
    x = torch.randn(31, 4, 128, generator=rng).bfloat16()
    w = torch.randn(128, generator=rng).bfloat16()
    cache = torch.randn(40, 64, generator=rng).bfloat16()
    pos = torch.randint(-2, 45, (3, 31), generator=rng)
    cs = cache if indexed else cache[pos.clamp(0, 39)]
    out = torch.empty_like(x, device=device)
    infini.ops.triton_qsa_rmsnorm_mrope(
        x.to(device), w.to(device), cs.to(device), 1e-6, [11, 11, 10], 64,
        pos.to(device) if indexed else None, out,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    torch.testing.assert_close(out.cpu(), reference(x, w, cache, pos), atol=0.01, rtol=0.01)
