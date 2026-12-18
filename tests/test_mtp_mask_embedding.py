import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_mask_embedding(device, dtype):
    if device != "npu":
        pytest.skip("Ascend kernels")

    npu = torch.device(device)
    x = torch.ones((2, 2, 64), dtype=torch.bfloat16, device=npu)
    positions = torch.tensor([[0, 1], [2, 0]], dtype=dtype, device=npu)
    infini.ops._deepseek_v4.mtp_mask_embedding(x, positions, stream=get_stream(npu))
    torch.testing.assert_close(
        x.cpu(), (positions.cpu() != 0).unsqueeze(-1).expand_as(x).bfloat16()
    )
