import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_short_metadata_buffer(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    lengths = torch.tensor([1], device=device, dtype=torch.int32)
    with pytest.raises(ValueError, match="supports|metadata"):
        infini.ops._deepseek_v4.quant_lightning_indexer_metadata_infinilm(
            lengths,
            lengths,
            64,
            1,
            128,
            0,
            0,
            1,
            1,
            1,
            "TND",
            "PA_BSND",
            512,
            3,
            2**63 - 1,
            2**63 - 1,
            4,
            torch.empty(1023, dtype=torch.int32, device=device),
            stream=get_stream(lengths.device),
        )
