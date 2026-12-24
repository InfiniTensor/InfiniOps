import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_clamp_ascend(device, implementation_index, dtype):
    if device != "npu" or not hasattr(infini.ops, "clamp"):
        pytest.skip("Requires the Ascend clamp kernel")
    host = torch.linspace(-2, 2, 128).reshape(4, 32).to(dtype)
    x = host.to(device)
    for slot in (implementation_index, None):
        kw = dict(stream=get_stream(device), implementation_index=slot)
        expected = host.clamp(-0.5, 0.75)
        out = torch.empty_like(expected, device=device)
        infini.ops.clamp(x, -0.5, 0.75, out, **kw)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        expected = host.clamp(max=0.5)
        out = torch.empty_like(expected, device=device)
        infini.ops.clamp(x, None, 0.5, out, **kw)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        expected = host.clamp(-1.0, 0.5)
        out = torch.empty_like(expected, device=device)
        infini.ops.clamp(x, x.new_tensor(-1.0), x.new_tensor(0.5), out, **kw)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(x.cpu(), host, rtol=0, atol=0)
