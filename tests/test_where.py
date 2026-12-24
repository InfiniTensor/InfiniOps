import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_where_ascend(device, implementation_index, dtype):
    if device != "npu" or not hasattr(infini.ops, "where"):
        pytest.skip("Requires the Ascend where kernel")
    host = torch.linspace(-2, 2, 128).reshape(4, 32).to(dtype)
    x = host.to(device)
    for slot in (implementation_index, None):
        kw = dict(stream=get_stream(device), implementation_index=slot)
        expected = torch.where(host > 0, host, -host)
        out = torch.empty_like(expected, device=device)
        infini.ops.where(x > 0, x, -x, out, **kw)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(x.cpu(), host, rtol=0, atol=0)
