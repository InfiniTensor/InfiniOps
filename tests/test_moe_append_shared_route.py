import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "MoeAppendSharedRoute"):
    pytest.skip(
        "`MoeAppendSharedRoute` is not available on this platform",
        allow_module_level=True,
    )


@pytest.mark.parametrize("k", [2, 31, 32, 65])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.smoke
def test_moe_append_shared_route(device, implementation_index, k, dtype):
    w = torch.rand(2, k, device=device, dtype=torch.float32)
    idx = torch.arange(2 * k, dtype=dtype, device=device).view(2, k)
    shared = (torch.randn(2, 1, device=device) * 0.2).bfloat16()
    y, z = (
        torch.empty(2, k + 1, device=device, dtype=torch.float32),
        torch.empty(2, k + 1, dtype=dtype, device=device),
    )
    infini.ops.moe_append_shared_route(
        w,
        idx,
        shared,
        -5,
        y,
        z,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(
        y.float(),
        torch.cat([w, shared.float().sigmoid()], 1).float(),
        rtol=0.02,
        atol=0.003,
    )
    torch.testing.assert_close(z, torch.cat([idx, torch.full_like(idx[:, :1], 4)], 1))
