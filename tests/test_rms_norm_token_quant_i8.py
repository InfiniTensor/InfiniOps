import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_normalize_and_quantize(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    x = torch.ones(4, 4096, device=device, dtype=torch.bfloat16)
    normalized = torch.empty_like(x)
    packed = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty(4, 1, device=device)
    infini.ops._deepseek_v4.rms_norm_token_quant_i8(
        x,
        torch.ones_like(x[0]),
        1e-6,
        normalized,
        packed,
        scale,
        stream=get_stream(x.device),
    )
    torch.testing.assert_close(normalized.cpu(), x.cpu())
    assert packed.cpu().eq(127).all()
    torch.testing.assert_close(scale.cpu() * 127, torch.ones(4, 1))
