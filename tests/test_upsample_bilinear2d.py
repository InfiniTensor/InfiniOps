import infini.ops as ops
import pytest
import torch
from torch.nn import functional as F

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("align_corners", [False, True])
def test_upsample_bilinear2d(device, implementation_index, dtype, align_corners):
    if device != "cuda" or not ops.UpsampleBilinear2d.active_implementation_indices(device):
        pytest.skip("requires a CUDA-family implementation")
    torch.manual_seed(42)
    # The vision position embedding is a view of a [height, width, channels] table.
    x = torch.randn(48, 48, 1152, dtype=dtype, device=device).permute(2, 0, 1)[None]
    out = torch.empty(1, 1152, 14, 18, dtype=dtype, device=device)
    ops.upsample_bilinear2d(
        x, [14, 18], align_corners, None, None, out,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    expected = F.interpolate(
        x.float(), size=(14, 18), mode="bilinear", align_corners=align_corners
    ).to(dtype)
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.0001)
