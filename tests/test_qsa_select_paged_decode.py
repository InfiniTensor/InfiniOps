import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "QsaSelectPagedDecode"):
    pytest.skip("Operator not built", allow_module_level=True)


def test_qsa_select_paged_decode(device, implementation_index):
    q = torch.ones(2, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.arange(8, device=device, dtype=q.dtype).view(2, 4, 1, 1).expand(-1, -1, 1, 128).contiguous()
    table = torch.tensor([[1, 0], [0, 1]], device=device, dtype=torch.int32)
    visible = torch.tensor([8, 1], device=device, dtype=torch.int32)
    out = torch.empty(2, 2, device=device, dtype=torch.int32)
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.qsa_select_paged_decode(q, k, table, visible, 8, 4, 1, out, **kwargs)
    assert out.tolist() == [[3, 2], [0, -1]]
    with pytest.raises((RuntimeError, ValueError)):
        infini.ops.qsa_select_paged_decode(q, k, table, visible, 7, 4, 1, out, **kwargs)


@pytest.mark.parametrize("prefill", [False, True])
def test_mars_qsa_long_topk(device, implementation_index, prefill):
    from tests.utils import cuda_family_platform

    if device != "cuda" or cuda_family_platform(infini.ops.QsaSelectPagedDecode) != "mars":
        pytest.skip("requires Mars QSA")
    lengths = [512, 1024, 1025, 2049, 8192, 32768]
    n = len(lengths)
    q = torch.ones(n, 4, 128, dtype=torch.bfloat16, device=device)
    rows = torch.arange(32768) % 101
    k = torch.empty(512, 64, 1, 128, device=device, dtype=q.dtype)
    k.copy_(rows.to(device=device, dtype=q.dtype).view(512, 64, 1, 1))
    pages = torch.arange(512, dtype=torch.int32).flip(0).repeat(n, 1)
    table = pages.to(device)
    visible = torch.tensor(lengths, dtype=torch.int32, device=device)
    out = torch.empty((n, 512), dtype=torch.int32, device=device)
    kw = dict(stream=get_stream(device), implementation_index=implementation_index)
    if prefill:
        starts = torch.arange(n + 1, device=device, dtype=torch.int32)
        infini.ops.qsa_select_paged_prefill(
            q, k, table, starts, visible, 2048, 4, 1, out, 131072, **kw
        )
    else:
        infini.ops.qsa_select_paged_decode(q, k, table, visible, 2048, 4, 1, out, **kw)
    scores = rows.view(-1, 64)[pages[0].long()].flatten()
    for i, length in enumerate(lengths):
        if length == 512:
            expected = torch.arange(512)
        else:
            expected = torch.argsort(scores[:length], descending=True, stable=True)[:512]
        assert out[i].tolist() == expected.tolist()
