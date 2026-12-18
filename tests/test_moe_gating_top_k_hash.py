import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_topk_rejects_zero(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    logits = torch.zeros(4, 256, device=device)
    ids = torch.empty(4, 8, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="supports|MoeGating"):
        infini.ops._deepseek_v4.moe_gating_top_k_hash(
            logits,
            None,
            None,
            None,
            0,
            1.0,
            torch.empty_like(ids, dtype=torch.float32),
            ids,
            torch.empty_like(logits),
            stream=get_stream(logits.device),
        )
