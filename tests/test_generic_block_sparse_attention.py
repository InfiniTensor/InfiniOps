import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_generic_block_sparse_attention_ascend(device, implementation_index):
    if device != "npu" or not hasattr(infini.ops, "generic_block_sparse_attention"):
        pytest.skip("Requires Ascend generic_block_sparse_attention")
    cu = torch.tensor([0, 3], device=device, dtype=torch.int64)
    lengths = torch.tensor([3], device=device, dtype=torch.int32)
    idx = torch.full((1, 1, 4104), -1, device=device, dtype=torch.int32)
    idx[0, 0, 0] = 0
    counts = torch.ones((1, 1), device=device, dtype=torch.int32)
    meta = torch.zeros(1024, dtype=torch.int32, device=device)
    args = (idx, counts, 2, 1, 256, [8, 4], cu, None, None, lengths,
            3, 128, "TND", "PA_BBND", 4, 3, 0, 0, -1, -1, 0, False)
    torch.npu.synchronize()
    stream = get_stream(device)
    infini.ops.generic_block_sparse_attention_metadata(*args, meta, stream=stream)
    rng = torch.Generator().manual_seed(11)
    q = torch.randn(3, 2, 256, generator=rng).bfloat16()
    k = torch.randn(1, 128, 1, 256, generator=rng).bfloat16()
    v = torch.randn(1, 128, 1, 256, generator=rng).bfloat16()
    pages = torch.tensor([[0]], device=device, dtype=torch.int32)
    mask = torch.zeros((1, 1, 16416), dtype=torch.int32)
    mask[0, 0, :3] = torch.tensor([7, 6, 4])
    scores = q.float() @ k[0, :3, 0].float().T / 16
    causal = torch.ones(3, 3, dtype=torch.bool).tril()
    ref = scores.masked_fill(~causal[:, None, :], -torch.inf).softmax(-1) @ v[0, :3, 0].float()
    q_dev, k_dev, v_dev, mask_dev = [t.to(device) for t in (q, k, v, mask)]
    torch.npu.synchronize()
    for slot in (implementation_index, None):
        out = torch.empty_like(q, device=device)
        lse = torch.empty(0, dtype=torch.float32, device=device)
        infini.ops.generic_block_sparse_attention(
            q_dev, k_dev, v_dev, idx, counts, [8, 4],
            meta, mask_dev, None, None, None, None, cu, None, None,
            lengths, pages, "TND", "PA_BBND", 4, 1 / 16, 3, 0, 0.0,
            0, -1, -1, False, 0, False, None, out, lse,
            stream=stream, implementation_index=slot,
        )
        torch.testing.assert_close(out.cpu().float(), ref, atol=0.02, rtol=0.02)
