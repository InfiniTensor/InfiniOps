import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_short_metadata_buffer(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    lens = torch.tensor([1], device=device, dtype=torch.int32)
    with pytest.raises(ValueError, match="supports|metadata"):
        infini.ops._deepseek_v4.sparse_attn_sharedkv_metadata(
            lens,
            lens,
            lens,
            lens,
            lens,
            8,
            1,
            512,
            32,
            1,
            1,
            0,
            0,
            4,
            4,
            3,
            128,
            0,
            "TND",
            "PA_ND",
            False,
            False,
            torch.empty(1023, dtype=torch.int32, device=device),
            stream=get_stream(lens.device),
        )
