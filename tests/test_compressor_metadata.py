import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_compressor_slot_format(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    rope = torch.zeros(32, 64, dtype=torch.bfloat16, device=device)
    lengths = torch.tensor([0, 4], device=device, dtype=torch.int32)
    out = torch.empty((1, 1, 1, 64), device=device, dtype=rope.dtype)
    # Format 2 requires a block and an offset for each row.
    with pytest.raises(ValueError, match="supports|Compressor"):
        infini.ops._deepseek_v4.compressor_metadata(
            rope,
            rope,
            lengths,
            lengths[:1],
            lengths.view(1, 2),
            32,
            2,
            4,
            1,
            out,
            torch.empty_like(out),
            lengths[:1],
            stream=get_stream(rope.device),
        )
