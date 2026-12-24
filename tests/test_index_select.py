import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_index_select_ascend(device, implementation_index, dtype):
    if device != "npu" or not hasattr(infini.ops, "index_select"):
        pytest.skip("Requires the Ascend index_select kernel")
    host = torch.linspace(-2, 2, 128).reshape(4, 32).to(dtype)
    x = host.to(device)
    idx = torch.tensor([3, 0, 0], dtype=torch.int32)
    for slot in (implementation_index, None):
        kw = dict(stream=get_stream(device), implementation_index=slot)
        expected = torch.index_select(host, 0, idx)
        out = torch.empty_like(expected, device=device)
        infini.ops.index_select(x, idx.to(device), 0, out, **kw)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(x.cpu(), host, rtol=0, atol=0)
