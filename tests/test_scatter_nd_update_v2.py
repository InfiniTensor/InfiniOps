import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_scatter_nd_update_v2(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    npu = torch.device(device)
    x = torch.zeros((4, 64), dtype=torch.bfloat16, device=npu)
    indices = torch.tensor([[2], [0]], dtype=torch.int32, device=npu)
    updates = torch.ones_like(x[:2])
    infini.ops._deepseek_v4.scatter_nd_update_v2(
        x, indices, updates, stream=get_stream(npu)
    )
    assert x.cpu().sum(-1).tolist() == [64, 0, 64, 0]
