import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("counts", ((4,), (2, 0, 3), (1, 33, 2)))
def test_grouped_int8_scaled_mm(device, counts):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "grouped_int8_scaled_mm"
    ):
        pytest.skip("requires the Cambricon DeepSeek V4 group GEMM operator")
    rows, n, k = sum(counts), 128, 256
    a = torch.randint(-127, 128, (rows, k), dtype=torch.int8)
    a_scale = torch.rand(rows) * 0.02
    b = torch.randint(-127, 128, (len(counts), n, k), dtype=torch.int8)
    b_scale = torch.rand(len(counts), n) * 0.02
    offsets = torch.tensor((0, *counts), dtype=torch.int32).cumsum(0).int()
    out = torch.empty(rows, n, dtype=torch.bfloat16, device=device)
    infini.ops._deepseek_v4.grouped_int8_scaled_mm(
        a.to(device),
        b.to(device),
        a_scale.to(device),
        b_scale.to(device),
        offsets.to(device) if len(counts) > 1 else None,
        out,
        stream=get_stream(out.device),
    )

    expected = []
    for i, (start, stop) in enumerate(zip(offsets.tolist(), offsets.tolist()[1:])):
        accum = a[start:stop].float() @ b[i].float().T
        expected.append((accum * a_scale[start:stop, None] * b_scale[i]).bfloat16())
    torch.testing.assert_close(out.cpu(), torch.cat(expected), atol=0.01, rtol=0.01)
