import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_unpaired_scales(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    x = torch.ones(4, 32, dtype=torch.int8, device=device)
    w = torch.ones(2, 32, 64, dtype=torch.int8, device=device)
    scale = torch.ones(2, 64, device=device, dtype=torch.bfloat16)
    out = torch.empty(4, 64, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="supports|MoeGrouped"):
        infini.ops._deepseek_v4.moe_grouped_matmul(
            x,
            w,
            scale,
            None,
            torch.tensor([2, 4], device=device),
            0,
            out,
            stream=get_stream(x.device),
        )
