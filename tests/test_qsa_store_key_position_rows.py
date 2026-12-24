import pytest
import torch

import infini.ops
from tests.utils import get_stream

if not hasattr(infini.ops, "QsaStoreKeyPositionRows"):
    pytest.skip("QSA cache store unavailable", allow_module_level=True)


@pytest.mark.parametrize("remap", [True, False])
def test_qsa_store_key_position_rows(device, implementation_index, remap):
    keys = torch.arange(640, dtype=torch.float32).reshape(5, 1, 128).bfloat16()
    pos = torch.arange(15, dtype=torch.int64).reshape(3, 5).t()
    slots = torch.tensor([7, 4, -1, 8, 0], dtype=torch.int64)
    idx = torch.tensor([3, 0, 2, 1, -1], dtype=torch.int32) if remap else None
    k = torch.zeros((2, 4, 1, 128), dtype=keys.dtype)
    p = torch.full((2, 4, 1, 3), -1, dtype=torch.int32)
    kc, pc = k.to(device), p.to(device)
    infini.ops.qsa_store_key_position_rows(
        kc, pc, slots.to(device), keys.to(device), pos.to(device),
        idx.to(device) if remap else None, stream=get_stream(device),
        implementation_index=implementation_index,
    )
    for i, s in enumerate(slots.tolist()):
        source = int(idx[i]) if remap else i
        if 0 <= s < 8 and source >= 0:
            k.flatten(0, 1)[s] = keys[source]
            p.flatten(0, 1)[s, 0] = pos[source].int()
    torch.testing.assert_close(kc.cpu(), k)
    torch.testing.assert_close(pc.cpu(), p)
