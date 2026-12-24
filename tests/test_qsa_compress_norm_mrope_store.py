import pytest
import torch

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "QsaCompressNormMropeStore"):
    pytest.skip("QSA compression unavailable", allow_module_level=True)

from tests.test_triton_qsa_rmsnorm_mrope import reference


@pytest.mark.parametrize("mapped", [False, True])
def test_qsa_compress_norm_mrope_store(device, implementation_index, mapped):
    rng = torch.Generator().manual_seed(913)
    x = torch.randn(6, 1, 128, generator=rng).bfloat16()
    positions = torch.randint(0, 30, (6, 1, 3), generator=rng)
    ring = torch.randn(2, 4, 1, 128, generator=rng).bfloat16()
    rp = torch.randint(0, 30, (2, 4, 1, 3), generator=rng)
    w = torch.randn(128, generator=rng).bfloat16()
    cs = torch.randn(30, 64, generator=rng).bfloat16()
    dest = torch.full((2, 4, 1, 128), -1., dtype=x.dtype, device=device)
    src = torch.arange(6, dtype=torch.int32).flip(0) if mapped else torch.arange(6)
    args = [x, positions, ring, torch.tensor([[1], [0]], dtype=torch.int32),
            torch.tensor([0, 0, 1, 1, 1, 1]), torch.tensor([0, 2, 6], dtype=torch.int32),
            torch.tensor([6, 7, 0, 1, 2, 3]), torch.tensor([-1, 2, -1, -1, -1, 5])]
    infini.ops.qsa_compress_norm_mrope_store(
        *(t.to(device) for t in args), 4, rp.to(device) if mapped else None,
        src.to(device) if mapped else None, w.to(device), cs.to(device), dest, 1e-6,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    pooled = torch.stack([torch.cat([ring[1, :2], x[src[:2]]]), x[src[2:]]])
    pooled = pooled.float().mean(1).bfloat16()
    p = torch.stack([rp[1, 0, 0], positions[src[2], 0]]).t() if mapped else torch.tensor([[4, 0]] * 3)
    expected = torch.full_like(dest, -1., device="cpu")
    expected.flatten(0, 1)[[2, 5]] = reference(pooled, w, cs, p)
    torch.testing.assert_close(dest.cpu(), expected, atol=0.01, rtol=0.01)
