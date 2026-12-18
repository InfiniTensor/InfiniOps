import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("truncate", [False, True])
def test_flash_mla_sparse_fwd(device, sink, truncate):
    if device != "mlu" or not hasattr(infini.ops, "flash_mla_sparse_fwd"):
        pytest.skip("requires Cambricon sparse attention")
    rows, heads, width, count = 16, 16, 512, 128
    q = torch.randn(rows, heads, width, dtype=torch.bfloat16)
    kv = torch.randn(count, 1, width, dtype=q.dtype)
    indices = torch.arange(count, dtype=torch.int32).repeat(rows, 1, 1)
    lengths = torch.arange(rows, dtype=torch.int32) + 64 if truncate else None
    bias = torch.linspace(2, 7, heads) if sink else None
    scale = width**-0.5
    logits = q.float() @ kv[:, 0].float().T * scale
    if truncate:
        logits.masked_fill_(torch.arange(count) >= lengths[:, None, None], -torch.inf)
    ref_lse = logits.logsumexp(-1)
    denom = torch.logaddexp(ref_lse, bias) if sink else ref_lse
    ref = (logits - denom[..., None]).exp() @ kv[:, 0].float()
    out = torch.empty_like(q, device=device)
    maximum = torch.empty_like(ref_lse, device=device)
    lse = torch.empty_like(maximum)
    args = [
        t.to(device) if t is not None else None for t in (q, kv, indices, bias, lengths)
    ]
    infini.ops.flash_mla_sparse_fwd(
        *args, scale, width, out, maximum, lse, stream=get_stream(out.device)
    )
    torch.testing.assert_close(out.cpu().float(), ref, atol=0.008, rtol=0.015)
    torch.testing.assert_close(maximum.cpu(), logits.amax(-1), atol=0.002, rtol=0.002)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=0.002, rtol=0.002)
