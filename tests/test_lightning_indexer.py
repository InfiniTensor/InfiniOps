import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_lightning_indexer_ascend(device, implementation_index):
    if device != "npu" or not hasattr(infini.ops, "lightning_indexer"):
        pytest.skip("Requires Ascend lightning_indexer")
    cu = torch.tensor([0, 3], device=device, dtype=torch.int32)
    lengths = torch.tensor([3], device=device, dtype=torch.int32)
    residual = torch.tensor([3], device=device, dtype=torch.int32)
    meta = torch.zeros(1024, dtype=torch.int32, device=device)
    args = (4, 1, 128, 512, cu, None, None, lengths, residual,
            1, -1, -1, "TND", "PA_BBND", 3, 4)
    torch.npu.synchronize()
    stream = get_stream(device)
    infini.ops.lightning_indexer_metadata(meta, *args, stream=stream)
    q = torch.ones(3, 4, 128, dtype=torch.bfloat16, device=device)
    k = torch.zeros(3, 32, 1, 128, dtype=q.dtype, device=device)
    k[0, :3] = torch.arange(1, 4).view(3, 1, 1).expand(3, 1, 128).to(k)
    w = torch.ones(3, 4, dtype=torch.float32, device=device)
    pages = torch.tensor([[0, 1, 2]], device=device, dtype=torch.int32)
    torch.npu.synchronize()
    for slot in (implementation_index, None):
        indices = torch.empty(3, 1, 512, dtype=torch.int32, device=device)
        values = torch.empty(0, dtype=torch.float32, device=device)
        infini.ops.lightning_indexer(
            q, k, w, 512, cu, None, None, lengths, residual, pages, None,
            meta, -1, "TND", "PA_BBND", 3, 4, 0, indices, values,
            stream=stream, implementation_index=slot,
        )
        for row in indices.cpu().view(3, -1):
            assert sorted(row[row >= 0].tolist()) == [0, 1, 2]
