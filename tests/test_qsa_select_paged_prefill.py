import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "QsaSelectPagedPrefill"):
    pytest.skip("Operator not built", allow_module_level=True)


def test_qsa_select_paged_prefill(device, implementation_index):
    q = torch.ones(2, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.arange(8, device=device, dtype=q.dtype).view(2, 4, 1, 1).expand(-1, -1, 1, 128).contiguous()
    table = torch.tensor([[1, 0], [0, 1]], device=device, dtype=torch.int32)
    visible = torch.tensor([8, 1], device=device, dtype=torch.int32)
    out = torch.empty(2, 2, device=device, dtype=torch.int32)
    starts = torch.tensor([3, 4, 5], device=device, dtype=torch.int32)
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.qsa_select_paged_prefill(q, k, table, starts, visible, 8, 4, 1, out, 32, **kwargs)
    assert out.tolist() == [[3, 2], [0, -1]]
    with pytest.raises((RuntimeError, ValueError)):
        infini.ops.qsa_select_paged_prefill(q, k, table, starts, visible, 7, 4, 1, out, 32, **kwargs)
