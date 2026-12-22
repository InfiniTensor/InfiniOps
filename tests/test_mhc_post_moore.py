"""Check both mix layouts on scalar and packed implementations."""

import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize(
    "rows,hidden",
    [(4, 4096), (8, 4096), (16, 4096), (32, 4096), (17, 129), (1024, 4096)],
)
@pytest.mark.parametrize("trailing_dim", [False, True])
def test_mhc_post_moore(device, rows, hidden, trailing_dim):
    backend = str(device).split(":")[0]
    if backend not in ("musa", "cuda") or not hasattr(infini.ops, "MhcPost"):
        pytest.skip("requires a supported mhc_post backend")
    indices = infini.ops.MhcPost.active_implementation_indices(backend)
    if backend == "cuda" and not indices:
        pytest.skip("no mhc_post provider in this build")
    assert 0 in indices
    gen = torch.Generator().manual_seed(217)
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, generator=gen)
    residual = torch.randn(rows, 4, hidden, dtype=x.dtype, generator=gen)
    post = torch.rand(rows, 4, generator=gen)
    comb = torch.rand(rows, 4, 4, generator=gen)
    expected = (
        x.float()[:, None, :] * post[..., None]
        + torch.bmm(comb.transpose(1, 2), residual.float())
    ).to(x.dtype)
    if trailing_dim:
        post = post.unsqueeze(-1)
    args = [t.to(device) for t in (x, residual, post, comb)]
    results = []
    for kwargs in ({}, {"implementation_index": 0}):
        out = torch.full_like(args[1], float("nan"))
        infini.ops.mhc_post(*args, out, stream=get_stream(args[0].device), **kwargs)
        results.append(out.cpu())
        torch.testing.assert_close(results[-1], expected, atol=0.008, rtol=0.008)
    assert torch.equal(*results)

    malformed = args[2].reshape(rows, 2, 2)
    with pytest.raises((ValueError, RuntimeError)):
        infini.ops.mhc_post(
            args[0],
            args[1],
            malformed,
            args[3],
            out,
            stream=get_stream(args[0].device),
        )
