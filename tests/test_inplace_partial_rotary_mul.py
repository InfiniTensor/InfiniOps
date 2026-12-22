import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_partial_rotation_inverse(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    npu = torch.device(device)
    x = torch.randn(4, 1, 8, 128, device=npu, dtype=torch.bfloat16)
    reference = x.cpu()
    sin = torch.ones((4, 1, 1, 64), device=npu, dtype=x.dtype)
    cos = torch.zeros_like(sin)
    infini.ops._deepseek_v4.inplace_partial_rotary_mul(
        x, cos, sin, 1, 64, 128, False, stream=get_stream(npu)
    )
    torch.testing.assert_close(x.cpu()[..., :64], reference[..., :64])
    assert not torch.equal(x.cpu(), reference)
    infini.ops._deepseek_v4.inplace_partial_rotary_mul(
        x, cos, sin, 1, 64, 128, True, stream=get_stream(npu)
    )
    torch.testing.assert_close(x.cpu(), reference)
    assert sin.cpu().eq(1).all()
