import pytest
import torch

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "PackQsaGroupIndicesNpu"):
    pytest.skip("QSA group packing unavailable", allow_module_level=True)


@pytest.mark.parametrize("fused", [True, False])
def test_pack_qsa_group_indices_npu(device, implementation_index, fused):
    ids = torch.arange(512, dtype=torch.int32).repeat(35, 1)
    pos = torch.arange(35, dtype=torch.int64)
    req = torch.zeros(35, dtype=torch.int32)
    req[-1] = -1
    lens = torch.tensor([31], dtype=torch.int32)
    result = torch.empty((35, 515), device=device, dtype=torch.int32)
    ref = torch.full_like(result, -1, device="cpu")
    for i in range(34):
        count = min(i + 1, 31) // 4
        ref[i, :count] = ids[i, :count]
        start = (i + 1) // 4 * 4
        for j in range(start, min(i + 1, 31)):
            ref[i, 512 + j - start] = j
    key = torch.randn(35, 1, 128).bfloat16()
    value = torch.randn_like(key)
    kc = torch.zeros(2, 32, 1, 128, dtype=key.dtype, device=device)
    vc = kc.clone()
    slots = torch.arange(35, dtype=torch.int64)
    src = slots.flip(0).int()
    opts = [key.to(device), value.to(device), kc, vc, slots.to(device), src.to(device)]
    infini.ops.pack_qsa_group_indices_npu(
        ids.to(device), pos.to(device), lens.to(device), req.to(device),
        4, 2048, result, *(opts if fused else [None] * 6),
        stream=get_stream(device), implementation_index=implementation_index,
    )
    torch.testing.assert_close(result.cpu(), ref)
    for cache, data in [(kc, key), (vc, value)]:
        expected = torch.zeros_like(cache, device="cpu")
        if fused:
            expected.flatten(0, 1)[:35] = data[src]
        torch.testing.assert_close(cache.cpu(), expected)
