import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_lightning_indexer_metadata_ascend(device, implementation_index):
    if device != "npu" or not hasattr(infini.ops, "lightning_indexer_metadata"):
        pytest.skip("Requires Ascend lightning_indexer_metadata")
    cu = torch.tensor([0, 3], device=device, dtype=torch.int32)
    lengths = torch.tensor([3], device=device, dtype=torch.int32)
    residual = torch.tensor([3], device=device, dtype=torch.int32)
    meta = torch.zeros(1024, dtype=torch.int32, device=device)
    args = (4, 1, 128, 512, cu, None, None, lengths, residual,
            1, -1, -1, "TND", "PA_BBND", 3, 4)
    meta.fill_(-1)
    second = torch.full_like(meta, -2)
    torch.npu.synchronize()
    stream = get_stream(device)
    infini.ops.lightning_indexer_metadata(
        meta, *args, stream=stream, implementation_index=implementation_index
    )
    infini.ops.lightning_indexer_metadata(second, *args, stream=stream)
    # Verified against CANN 9.3.0.P253 for this short single-sequence case.
    assert meta.cpu().count_nonzero() == 0
    torch.testing.assert_close(meta.cpu(), second.cpu(), rtol=0, atol=0)
