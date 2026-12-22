import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_identity_unpermute(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    x = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
    indices = torch.arange(8, dtype=torch.int32, device=device)
    probs = torch.ones(8, 1, device=device, dtype=x.dtype)
    out = torch.empty_like(x)
    infini.ops._deepseek_v4.moe_token_unpermute(
        x, indices, probs, out, stream=get_stream(x.device)
    )
    torch.testing.assert_close(out.cpu(), x.cpu())
