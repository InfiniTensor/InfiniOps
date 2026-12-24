import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_ge_ascend(device, implementation_index, dtype):
    if device != "npu" or not hasattr(infini.ops, "ge"):
        pytest.skip("Requires the Ascend ge kernel")
    host = torch.linspace(-2, 2, 128).reshape(4, 32).to(dtype)
    x = host.to(device)
    for slot in (implementation_index, None):
        kw = dict(stream=get_stream(device), implementation_index=slot)
        expected = host >= -0.5
        out = torch.empty_like(expected, device=device)
        infini.ops.ge(x, -0.5, out, **kw)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        expected = host >= -host
        out = torch.empty_like(expected, device=device)
        infini.ops.ge(x, -x, out, **kw)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(x.cpu(), host, rtol=0, atol=0)
