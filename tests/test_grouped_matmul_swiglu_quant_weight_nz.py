import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_requires_nz_weight(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    x = torch.ones(4, 32, device=device, dtype=torch.int8)
    weight = torch.ones(2, 32, 64, device=device, dtype=torch.int8)
    scales = torch.ones(2, 64, device=device)
    groups = torch.tensor([2, 4], device=device)
    with pytest.raises(ValueError, match="supports|SwiGlu"):
        infini.ops._deepseek_v4.grouped_matmul_swiglu_quant_weight_nz(
            x,
            weight,
            scales,
            scales[0, :4],
            groups,
            None,
            None,
            10.0,
            torch.empty_like(x),
            scales[1, :4],
            None,
            stream=get_stream(x.device),
        )
