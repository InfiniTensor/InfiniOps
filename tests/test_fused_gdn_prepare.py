import pytest
import torch

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "FusedGdnPrepare"):
    pytest.skip("GDN prepare unavailable", allow_module_level=True)


@pytest.mark.parametrize("n", [1, 33, 257])
def test_fused_gdn_prepare(device, implementation_index, n):
    x = torch.randn(n, 1544).bfloat16()
    src = x.to(device)
    proj, ba = src[:, :1536], src[:, 1536:]
    qkv = torch.empty(n, 1024, dtype=x.dtype, device=device)
    z = proj[:, 1024:].view(n, 4, 128)
    b = torch.empty(n, 4, dtype=x.dtype, device=device)
    a = torch.empty_like(b)
    core = torch.ones(n, 4, 128, dtype=x.dtype, device=device)
    infini.ops.fused_gdn_prepare(
        proj, ba, 1024, 4, 128, qkv, z, b, a, core,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    for actual, ref in zip((qkv, z, b, a), x.split([1024, 512, 4, 4], dim=1)):
        torch.testing.assert_close(actual.cpu().reshape(n, -1), ref, rtol=0, atol=0)
    assert not core.cpu().count_nonzero()
