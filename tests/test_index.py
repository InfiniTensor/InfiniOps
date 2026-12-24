import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_index_ascend(device, implementation_index):
    if device != "npu" or not hasattr(infini.ops, "index"):
        pytest.skip("Requires Ascend index")
    stream = get_stream(device)
    x = torch.arange(48, dtype=torch.float32).reshape(6, 8)
    ids = torch.tensor([5, 1, 2, 2], dtype=torch.int64)
    for slot in (implementation_index, None):
        out = torch.empty((4, 8), device=device)
        infini.ops.index(x.to(device), [ids.to(device)], out,
                         stream=stream, implementation_index=slot)
        torch.testing.assert_close(out.cpu(), x[ids], rtol=0, atol=0)
