import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_uniform_mixing(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    x = torch.ones(2, 4, 4096, device=device, dtype=torch.bfloat16)
    y = torch.empty((2, 4096), device=device, dtype=x.dtype)
    post = torch.empty((2, 4), device=device)
    comb = torch.empty((2, 4, 4), device=device)
    infini.ops._deepseek_v4.hc_pre(
        x,
        torch.zeros(24, 16384, device=device),
        torch.zeros(3, device=device),
        torch.zeros(24, device=device),
        4,
        20,
        1e-6,
        1e-6,
        y,
        post,
        comb,
        stream=get_stream(x.device),
    )
    torch.testing.assert_close(y.cpu(), torch.full_like(y.cpu(), 2))
    torch.testing.assert_close(post.cpu(), torch.ones_like(post.cpu()))
    torch.testing.assert_close(comb.cpu(), torch.full_like(comb.cpu(), 0.25))
