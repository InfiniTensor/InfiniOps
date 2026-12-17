import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_lse_required_when_requested(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    q = torch.ones(1, 8, 512, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    with pytest.raises(ValueError, match="supports|SparseAttnSharedkv"):
        infini.ops._deepseek_v4.sparse_attn_sharedkv(
            q,
            *([None] * 13),
            1.0,
            4,
            4,
            3,
            0,
            0,
            128,
            0,
            "TND",
            "PA_ND",
            True,
            out,
            None,
            stream=get_stream(q.device),
        )
