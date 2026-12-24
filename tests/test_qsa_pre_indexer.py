import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "QsaPreIndexer"):
    pytest.skip("Operator not built", allow_module_level=True)


def test_qsa_pre_indexer(device, implementation_index):
    def i32(x):
        return torch.tensor(x, device=device, dtype=torch.int32)
    pos = torch.arange(4, device=device, dtype=torch.long)
    q = torch.ones(4, 512, device=device, dtype=torch.bfloat16)
    k = torch.ones(4, 128, device=device, dtype=q.dtype)
    trig = torch.zeros(4, 64, device=device, dtype=q.dtype)
    trig[:, :32] = 1
    weight = torch.zeros(128, device=device, dtype=q.dtype)
    state = torch.zeros(1, 4, 1, 128, device=device, dtype=q.dtype)
    cache, out = torch.zeros_like(state), torch.empty_like(q.view(4, 4, 128))
    slots = torch.tensor([-1, -1, -1, 0], device=device)
    args = (q, k, pos, trig, weight, weight, pos, i32([[0]]), i32([0, 4]), pos, slots, i32([[0, 0]]))
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.qsa_pre_indexer(*args, 1e-6, 4, None, None, out, state, cache, **kwargs)
    assert (out == 1).all() and (state == 1).all() and (cache[0, 0] == 1).all()
    assert cache[0, 1:].count_nonzero() == 0
    with pytest.raises((RuntimeError, ValueError)):
        infini.ops.qsa_pre_indexer(*args, 1e-6, 0, None, None, out, state, cache, **kwargs)
