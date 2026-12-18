import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize(
    "experts,n,k", [(1, 32, 64), (3, 96, 256), (1, 4608, 5120), (1, 5120, 2304)]
)
def test_pack_channel_int4(device, implementation_index, experts, n, k):
    weight = torch.randint(
        -(2**31), 2**31 - 1, (experts, n, k // 8), device=device, dtype=torch.int32
    )
    scale = torch.rand((experts, n, 1), device=device, dtype=torch.bfloat16)
    packed = torch.empty((experts, n, k // 2), device=device, dtype=torch.int8)
    converted = torch.empty_like(scale, dtype=torch.float32)
    infini.ops.pack_channel_int4(
        weight,
        scale,
        packed,
        converted,
        stream=get_stream(weight.device),
        implementation_index=implementation_index,
    )
    # Invert the HIPC N32 tile and compare to the original low-first offset binary.
    blocks = packed.view(experts, k // 64, n // 32, 4, 32, 8).permute(0, 2, 4, 1, 3, 5)
    lanes = (
        blocks.reshape(experts, n // 32, 4, 4, 2, k // 2)
        .transpose(2, 3)
        .reshape(experts, n, k // 8, 4)
    )
    decoded = torch.cat((lanes >> 4, (lanes << 4) >> 4), dim=-1)
    expected = (
        weight[..., None] >> (4 * torch.arange(8, device=device, dtype=torch.int32))
        & 15
    ) - 8
    torch.testing.assert_close(decoded, expected.to(torch.int8), rtol=0, atol=0)
    torch.testing.assert_close(converted, scale.float() / 16, rtol=0, atol=0)
