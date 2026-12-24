import pytest
import torch
import torch.nn.functional as F

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "UpsampleBilinear2d"):
    pytest.skip("UpsampleBilinear2d unavailable", allow_module_level=True)


@pytest.mark.parametrize("align", [True, False])
def test_upsample_bilinear2d(device, implementation_index, align):
    x = torch.randn(1, 48, 48, 128).bfloat16().permute(0, 3, 1, 2)
    y = torch.empty((1, 128, 28, 36), device=device, dtype=x.dtype)
    infini.ops.upsample_bilinear2d(
        x.to(device), [28, 36], align, None, None, y,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    ref = F.interpolate(x.float(), size=(28, 36), mode="bilinear", align_corners=align)
    torch.testing.assert_close(y.cpu().float(), ref, atol=0.004, rtol=0.005)
