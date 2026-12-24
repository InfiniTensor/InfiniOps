import torch
import pytest

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "TritonSplitQkvRmsnormMrope"):
    pytest.skip("QKV MRoPE unavailable", allow_module_level=True)


@pytest.mark.parametrize("indexed", [False, True])
def test_triton_split_qkv_rmsnorm_mrope(device, implementation_index, indexed):
    rng = torch.Generator().manual_seed(391)
    n = 41
    def rand(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()
    x = rand(n, 1536)
    qw, kw = rand(256), rand(256)
    table = rand(70, 64)
    pos = torch.randint(0, 70, (3, n), generator=rng)
    cache = table if indexed else table[pos]
    outputs = [torch.empty(n, size, dtype=x.dtype, device=device) for size in (512, 256, 256, 512)]
    infini.ops.triton_split_qkv_rmsnorm_mrope(
        x.to(device), qw.to(device), kw.to(device), cache.to(device),
        2, 1, 256, 1e-6, [11, 11, 10], True, 64, None, None, True,
        pos.to(device) if indexed else None, 1., *outputs,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    qg, k, v = x.split([1024, 256, 256], dim=1)
    q, gate = qg.reshape(n, 2, 512).chunk(2, dim=-1)
    j = torch.arange(32)
    cos, sin = (table[pos[j % 3].t(), j + shift].float()[:, None] for shift in (0, 32))
    for rows, w, y in zip((q, k[:, None]), (qw, kw), outputs[:2]):
        ref = torch.nn.functional.rms_norm(rows.float(), (256,), (1 + w).float(), eps=1e-6)
        a, b = ref[:, :, :32].clone(), ref[:, :, 32:64].clone()
        ref[:, :, :32] = a * cos - b * sin
        ref[:, :, 32:64] = b * cos + a * sin
        torch.testing.assert_close(y.cpu(), ref.flatten(1).bfloat16(), atol=0.002, rtol=0.01)
    torch.testing.assert_close(outputs[2].cpu(), v, atol=0, rtol=0)
    torch.testing.assert_close(outputs[3].cpu(), gate.flatten(1), atol=0, rtol=0)
