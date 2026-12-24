import pytest
import torch

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "Mm"):
    pytest.skip("Mm is not available on this platform", allow_module_level=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows,transpose", [(1, True), (29, False), (64, True)])
def test_mm(device, implementation_index, dtype, rows, transpose):
    rng = torch.Generator().manual_seed(79)
    a = torch.randn(rows, 128, generator=rng).to(dtype)
    b = torch.randn(256, 128, generator=rng).to(dtype).t()
    if not transpose:
        b = b.contiguous()
    out = torch.empty((rows, 256), device=device, dtype=dtype)
    infini.ops.mm(
        a.to(device),
        b.to(device),
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    ref = torch.mm(a.float(), b.float()).to(dtype)
    # Different FP32 accumulation orders can round to adjacent FP16/BF16 values.
    rtol = max(2e-5, torch.finfo(dtype).eps)
    torch.testing.assert_close(out.cpu(), ref, atol=2e-5, rtol=rtol)


def test_mm_invalid_shape(device, implementation_index):
    a = torch.ones((2, 3), device=device)
    with pytest.raises((ValueError, RuntimeError)):
        infini.ops.mm(
            a, a, a,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
