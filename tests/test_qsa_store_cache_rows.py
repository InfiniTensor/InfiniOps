import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "QsaStoreCacheRows"):
    pytest.skip("Operator not built", allow_module_level=True)


@pytest.mark.parametrize("rank", [2, 3])
def test_qsa_store_cache_rows(device, implementation_index, rank):
    cache = torch.zeros(2, 4, 1, 128, device=device, dtype=torch.bfloat16)
    rows = torch.randn(4, 128, device=device, dtype=cache.dtype)
    slots = torch.tensor([7, -1, 8, 0], device=device)
    ref = cache.clone()
    ref[1, 3, 0], ref[0, 0, 0] = rows[0], rows[3]
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.qsa_store_cache_rows(cache, slots, rows if rank == 2 else rows[:, None], **kwargs)
    torch.testing.assert_close(cache, ref, rtol=0, atol=0)
    with pytest.raises((RuntimeError, ValueError)):
        infini.ops.qsa_store_cache_rows(cache, slots, rows[:2], **kwargs)
