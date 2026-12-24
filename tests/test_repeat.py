import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_repeat_ascend(device, implementation_index):
    if device != "npu" or not hasattr(infini.ops, "repeat"):
        pytest.skip("Requires Ascend repeat")
    stream = get_stream(device)
    x = torch.arange(24, dtype=torch.int32).reshape(3, 8)
    for slot in (implementation_index, None):
        out = torch.empty((6, 24), device=device, dtype=x.dtype)
        infini.ops.repeat(x.to(device), [2, 3], out, stream=stream,
                          implementation_index=slot)
        torch.testing.assert_close(out.cpu(), x.repeat(2, 3), rtol=0, atol=0)
