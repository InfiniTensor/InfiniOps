"""Check both supported mix layouts and scalar/packed Moore kernels."""

import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("rows,hidden", [(4, 4096), (8, 4096), (16, 4096),
                                          (32, 4096), (17, 129), (1024, 4096)])
@pytest.mark.parametrize("trailing_dim", [False, True])
def test_mhc_post_moore(device, rows, hidden, trailing_dim):
    if str(device).split(":")[0] != "musa" or not hasattr(infini.ops, "MhcPost"):
        pytest.skip("requires Moore MhcPost")
    indices = infini.ops.MhcPost.active_implementation_indices("musa")
    assert 0 in indices
    gen = torch.Generator().manual_seed(217)
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, generator=gen)
    residual = torch.randn(rows, 4, hidden, dtype=x.dtype, generator=gen)
    post = torch.rand(rows, 4, generator=gen)
    comb = torch.rand(rows, 4, 4, generator=gen)
    expected = (x.float()[:, None, :] * post[..., None]
                + torch.bmm(comb.transpose(1, 2), residual.float())).to(x.dtype)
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
