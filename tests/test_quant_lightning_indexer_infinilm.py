import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("scale_shape", [(), (2, 32), (1, 32, 1), (2, 32, 2)])
def test_key_scale_layout(device, scale_shape):
    if device != "npu":
        pytest.skip("Ascend kernels")

    def buf(shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device=device)

    with pytest.raises(ValueError, match="supports|QLI"):
        infini.ops._deepseek_v4.quant_lightning_indexer_infinilm(
            buf((1, 4, 128), torch.int8),
            buf((2, 32, 1, 128), torch.int8),
            buf((1, 4), torch.float16),
            buf((1, 4), torch.float16),
            buf(scale_shape, torch.float16),
            buf((1,)),
            buf((1,)),
            buf((1, 2)),
            buf((1024,)),
            0,
            0,
            "TND",
            "PA_BSND",
            32,
            3,
            2**63 - 1,
            2**63 - 1,
            4,
            False,
            buf((1, 1, 32)),
            buf((0,), torch.float32),
            stream=get_stream(torch.device(device)),
        )
