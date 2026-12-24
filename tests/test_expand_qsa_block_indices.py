import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "ExpandQsaBlockIndices"):
    pytest.skip("Operator not built", allow_module_level=True)


def test_expand_qsa_block_indices(device, implementation_index):
    blocks = torch.tensor([[1, 0], [0, -1], [-1, -1]], device=device, dtype=torch.int32)
    pos = torch.tensor([9, 3, 1], device=device)
    visible = torch.tensor([2, 1, 0], device=device)
    out = torch.empty(3, 12, device=device, dtype=torch.int32)
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.expand_qsa_block_indices(blocks, pos, visible, 4, 8, out, **kwargs)
    expected = [[4, 5, 6, 7, 0, 1, 2, 3, 8, 9, -1, 10],
                [0, 1, 2, 3] + [-1] * 7 + [4], [0, 1] + [-1] * 9 + [2]]
    torch.testing.assert_close(out, torch.tensor(expected, device=device, dtype=out.dtype))
    with pytest.raises((RuntimeError, ValueError)):
        infini.ops.expand_qsa_block_indices(blocks, pos, visible, 4, 7, out, **kwargs)
