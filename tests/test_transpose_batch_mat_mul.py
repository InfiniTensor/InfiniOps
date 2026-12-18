import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("transpose", [False, True])
def test_transpose_batch_mat_mul(device, transpose):
    if device != "npu":
        pytest.skip("Ascend kernels")

    npu = torch.device(device)
    x = torch.randn(4, 2, 64).half()
    w = torch.randn(2, 64, 32).half()
    expected = torch.einsum("tgk,gkn->tgn", x.float(), w.float()).half()
    out = torch.empty_like(expected.contiguous(), device=npu)
    rhs = w.transpose(1, 2).contiguous() if transpose else w
    infini.ops._deepseek_v4.transpose_batch_mat_mul(
        x.to(npu), rhs.to(npu), transpose, out, stream=get_stream(npu)
    )
    torch.testing.assert_close(out.cpu(), expected, rtol=0.002, atol=0.002)
