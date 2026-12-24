import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "QsaSparsePagedAttention"):
    pytest.skip("Operator not built", allow_module_level=True)


@pytest.mark.parametrize("prefill", [True, False])
def test_qsa_sparse_paged_attention(device, implementation_index, prefill):
    q = torch.randn(2, 4, 256, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 4, 1, 256, device=device, dtype=q.dtype)
    v = torch.randn_like(k)
    gate = torch.randn_like(q)
    ids = torch.tensor([[0, 5, -1, 2], [-1, -1, -1, 0]], device=device, dtype=torch.int32)
    table = torch.tensor([[1, 0]], device=device, dtype=torch.int32)
    req = torch.zeros(2, device=device, dtype=torch.int32)
    out = torch.empty_like(q)
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.qsa_sparse_paged_attention(q, k, v, ids, table, req, gate, prefill, out, **kwargs)
    scores = q[0].float() @ k.view(-1, 256)[[4, 1]].float().T / 16
    ref = scores.softmax(-1) @ v.view(-1, 256)[[4, 1]].float()
    ref = ref.bfloat16().float() * gate[0].float().sigmoid()
    torch.testing.assert_close(out[0].float(), ref, rtol=0.02, atol=0.01)
    assert out[1].count_nonzero() == 0
    with pytest.raises((RuntimeError, ValueError)):
        infini.ops.qsa_sparse_paged_attention(q, k, v, ids.long(), table, req, gate, prefill, out, **kwargs)


def test_qsa_split_decode_replay(device, implementation_index):
    from tests.utils import cuda_family_platform

    if device != "cuda" or cuda_family_platform(infini.ops.QsaSparsePagedAttention) != "mars":
        pytest.skip("requires Mars QSA")
    torch.manual_seed(43)
    q = torch.randn(2, 4, 256, device=device, dtype=torch.bfloat16)
    k = torch.randn(16, 256, 1, 256, device=device, dtype=q.dtype)
    v = torch.randn_like(k)
    gate = torch.randn_like(q)
    ids = torch.full((2, 2052), -1, device=device, dtype=torch.int32)
    ids[:, :2048] = torch.arange(2048, device=device, dtype=torch.int32)
    ids[:, -1] = 2048
    table = torch.arange(16, device=device, dtype=torch.int32).flip(0).view(2, 8)
    req = torch.arange(2, device=device, dtype=torch.int32)
    out = torch.empty_like(q)
    scratch = torch.empty(2 * 4 * 32 * 258 * 4, dtype=torch.uint8, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        infini.ops.qsa_sparse_paged_attention(
            q, k, v, ids, table, req, gate, False, out,
            stream=get_stream(device), implementation_index=implementation_index,
            workspace=scratch,
        )
    for length in (2048, 259, 1):
        ids[0, -1] = length
        ids[1, -1] = 0
        table.copy_(table.flip(0))
        out.fill_(float("nan"))
        graph.replay()
        pages = table[0].long()
        keys = k[pages].view(-1, 256)[:length].float()
        values = v[pages].view(-1, 256)[:length].float()
        logits = q[0].float() @ keys.T / 16
        ref = (logits.softmax(-1) @ values).bfloat16().float() * gate[0].float().sigmoid()
        torch.testing.assert_close(out[0].float(), ref, rtol=0.02, atol=0.002)
        assert out[1].count_nonzero() == 0
