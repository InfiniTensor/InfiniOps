import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "QsaCompressGroupsWithRatio"):
    pytest.skip("Operator not built", allow_module_level=True)


@pytest.mark.parametrize("use_rope", [False, True])
def test_qsa_compress_groups_with_ratio(device, implementation_index, use_rope):
    raw = torch.full((2, 1, 128), 3, device=device, dtype=torch.bfloat16)
    state = torch.ones(1, 4, 1, 128, device=device, dtype=raw.dtype)
    pos = torch.zeros(2, 1, 3, device=device, dtype=torch.long)
    rope = torch.full((1, 4, 1, 3), 9, device=device, dtype=torch.long) if use_rope else None
    def meta(values):
        return torch.tensor(values, device=device, dtype=torch.int32)
    args = (raw, pos, state, meta([[0]]), meta([0, 0]), meta([0, 2]), meta([6, 7]), meta([-1, 0]), rope)
    y, p = torch.empty_like(raw), torch.empty_like(pos[:, 0])
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.qsa_compress_groups_with_ratio(*args, 4, y, p, **kwargs)
    assert y[0].count_nonzero() == 0 and (y[1] == 2).all()
    assert p.tolist() == [[0] * 3, [9 if use_rope else 4] * 3]
    with pytest.raises((RuntimeError, ValueError)):
        infini.ops.qsa_compress_groups_with_ratio(*args, 0, y, p, **kwargs)
