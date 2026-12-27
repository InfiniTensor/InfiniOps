import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_residual_identity(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    x = torch.ones(1, 2, 4096, device=device, dtype=torch.bfloat16)
    residual = torch.randn(1, 2, 4, 4096, device=device, dtype=x.dtype)
    post = torch.zeros((1, 2, 4), device=device)
    comb = torch.eye(4, device=device).repeat(1, 2, 1, 1)
    out = torch.empty_like(residual)
    infini.ops._deepseek_v4.hc_post(
        x, residual, post, comb, out, stream=get_stream(x.device)
    )
    torch.testing.assert_close(out.cpu(), residual.cpu())
