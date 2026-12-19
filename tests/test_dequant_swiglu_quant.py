import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_static_quant_requires_scale(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    x = torch.ones(4, 64, dtype=torch.int32, device=device)
    s = torch.ones(4, device=device)
    groups = torch.tensor([4], device=device)
    with pytest.raises(ValueError, match="supports|DequantSwigluQuant"):
        infini.ops._deepseek_v4.dequant_swiglu_quant(
            x,
            s,
            s,
            None,
            None,
            None,
            groups,
            True,
            "static",
            1,
            10.0,
            torch.empty(4, 32, device=device, dtype=torch.int8),
            torch.empty_like(s),
            stream=get_stream(x.device),
        )
