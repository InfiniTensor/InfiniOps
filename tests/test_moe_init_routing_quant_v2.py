import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize(
    "routing, dtype, expected",
    [
        ("moe_init_routing_quant_v2", torch.int32, [2, 1, 1, 0]),
        ("moe_init_routing_quant_v2_cumulative", torch.int32, [2, 3, 4, 4]),
        ("moe_init_routing_v3_cumulative", torch.int64, [2, 3, 4, 4]),
    ],
)
def test_routing_counts(device, routing, dtype, expected):
    if device != "npu":
        pytest.skip("Ascend kernels")

    op = getattr(infini.ops, routing, None)
    if op is None:
        pytest.skip("Routing provider not built")
    x = torch.ones(4, 256, dtype=torch.bfloat16, device=device)
    idx = torch.tensor([[1], [0], [2], [0]], dtype=torch.int32, device=device)
    counts = torch.empty(4, dtype=dtype, device=device)
    rows = torch.empty(4, dtype=torch.int32, device=device)
    scale = torch.empty(4, device=device)
    packed = torch.empty_like(x, dtype=torch.int8)
    op(x, idx, packed, rows, counts, scale, stream=get_stream(x.device))
    assert counts.tolist() == expected
    assert packed.cpu().eq(127).all()
