import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_half_gates(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    x = torch.ones(2, 4, 4096, device=device, dtype=torch.bfloat16)
    out = torch.empty((2, 4096), device=device, dtype=x.dtype)
    infini.ops._deepseek_v4.hc_head(
        x,
        torch.zeros(4, 16384, device=device),
        torch.ones(1, device=device),
        torch.zeros(4, device=device),
        torch.ones(16384, device=device),
        1e-6,
        out,
        stream=get_stream(x.device),
    )
    torch.testing.assert_close(out.cpu(), torch.full_like(out.cpu(), 2))
