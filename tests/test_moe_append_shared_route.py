import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "MoeAppendSharedRoute"):
    pytest.skip(
        "`MoeAppendSharedRoute` is not available on this platform",
        allow_module_level=True,
    )


def test_moe_append_shared_route(device, implementation_index):
    w = torch.rand(2, 2, device=device, dtype=torch.float32)
    idx = torch.tensor([[1, 2], [3, 0]], dtype=torch.int32, device=device)
    shared = (torch.randn(2, 1, device=device) * 0.2).bfloat16()
    y, z = (
        torch.empty(2, 3, device=device, dtype=torch.float32),
        torch.empty(2, 3, dtype=torch.int32, device=device),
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
