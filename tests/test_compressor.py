import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_compressor_requires_fp32_state(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    def bf(*shape):
        return torch.zeros(shape, dtype=torch.bfloat16, device=device)

    state = bf(1, 8, 512)
    lengths = torch.tensor([0, 4], device=device, dtype=torch.int32)
    with pytest.raises(ValueError, match="supports|Compressor"):
        infini.ops._deepseek_v4.compressor(
            bf(4, 4096),
            bf(256, 4096),
            bf(256, 4096),
            state,
            bf(4, 256).float(),
            bf(128),
            bf(1, 64),
            bf(1, 64),
            lengths.view(1, 2),
            lengths,
            lengths[:1],
            64,
            4,
            2,
            1e-6,
            1,
            1,
            bf(1, 128),
            stream=get_stream(state.device),
        )
