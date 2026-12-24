import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_generic_block_sparse_attention_metadata_ascend(device, implementation_index):
    if device != "npu" or not hasattr(infini.ops, "generic_block_sparse_attention_metadata"):
        pytest.skip("Requires Ascend generic_block_sparse_attention_metadata")
    cu = torch.tensor([0, 3], device=device, dtype=torch.int64)
    lengths = torch.tensor([3], device=device, dtype=torch.int32)
    idx = torch.full((1, 1, 4104), -1, device=device, dtype=torch.int32)
    idx[0, 0, 0] = 0
    counts = torch.ones((1, 1), device=device, dtype=torch.int32)
    meta = torch.zeros(1024, dtype=torch.int32, device=device)
    args = (idx, counts, 2, 1, 256, [8, 4], cu, None, None, lengths,
            3, 128, "TND", "PA_BBND", 4, 3, 0, 0, -1, -1, 0, False)
    second = torch.zeros_like(meta)
    torch.npu.synchronize()
    stream = get_stream(device)
    infini.ops.generic_block_sparse_attention_metadata(
        *args, meta, stream=stream, implementation_index=implementation_index
    )
    infini.ops.generic_block_sparse_attention_metadata(*args, second, stream=stream)
    assert meta.cpu().count_nonzero() > 0
    torch.testing.assert_close(meta.cpu(), second.cpu(), rtol=0, atol=0)
