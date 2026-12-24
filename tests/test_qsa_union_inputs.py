import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("k", [7, 511, 512])
def test_qsa_union_inputs(device, implementation_index, k):
    if device != "npu" or not hasattr(infini.ops, "QsaUnionInputs"):
        pytest.skip("Requires Ascend QSA")
    compact = torch.full((3, k + 3), -1, dtype=torch.int32)
    compact[0, :3] = torch.tensor([1, 1, 4])
    compact[1, :2] = torch.tensor([2, 1])
    lengths = torch.tensor([13, 12, 15], dtype=torch.int32)
    rows = torch.full((2, 8), -1, dtype=torch.int32)
    rows[0, :2] = torch.tensor([0, 1])
    rows[1, 0] = 2

    width = 8 * (k + 1)
    indices = torch.full((1, 2, width), -1, dtype=torch.int32)
    counts = torch.zeros(1, 2, dtype=torch.int32)
    mask = torch.zeros(1, 2, width * 4, dtype=torch.int32)
    for group, lanes in enumerate(rows.tolist()):
        blocks = {}
        for lane, row in enumerate(lanes):
            if row < 0:
                continue
            full, tail = divmod(int(lengths[row]), 4)
            selected = {i for i in compact[row].tolist() if 0 <= i < full}
            if tail:
                selected.add(full)
            for block in selected:
                bits = blocks.setdefault(block, [0] * 4)
                for j in range(tail if block == full else 4):
                    bits[j] |= 1 << lane
        counts[0, group] = len(blocks)
        for j, block in enumerate(sorted(blocks)):
            indices[0, group, j] = block
            mask[0, group, 4 * j : 4 * j + 4] = torch.tensor(blocks[block])

    refs = (indices, counts, mask)
    inputs = [x.to(device) for x in (compact, lengths, rows)]
    for slot in (implementation_index, None):
        outputs = [torch.empty_like(x, device=device) for x in refs]
        infini.ops.qsa_union_inputs(
            *inputs, *outputs, stream=get_stream(device), implementation_index=slot
        )
        for actual, ref in zip(outputs, refs):
            torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)


def test_qsa_union_inputs_saturated(device, implementation_index):
    if device != "npu" or not hasattr(infini.ops, "QsaUnionInputs"):
        pytest.skip("Requires Ascend QSA")
    # More groups than hardware workers. Each lane contributes 512 distinct
    # blocks plus one partial block shared by all lanes.
    groups = 51
    rows = groups * 8
    packed = torch.full((rows, 515), -1, dtype=torch.int32)
    packed[:, :512] = torch.arange(4096).reshape(8, 512).repeat(groups, 1)
    visible = torch.full((rows,), 65539, dtype=torch.int32)
    mapping = torch.arange(rows, dtype=torch.int32).view(groups, 8)
    expected = torch.full((4104,), -1, dtype=torch.int32)
    expected[:4096] = torch.arange(4096)
    expected[4096] = 16384
    bits = torch.zeros(4104, 4, dtype=torch.int32)
    bits[:4096] = (1 << torch.arange(8)).repeat_interleave(512)[:, None]
    bits[4096, :3] = 255
    inputs = [t.to(device) for t in (packed, visible, mapping)]
    refs = [expected.expand(1, groups, -1),
            torch.full((1, groups), 4097, dtype=torch.int32),
            bits.flatten().expand(1, groups, -1)]
    outputs = [torch.empty(t.shape, dtype=t.dtype, device=device) for t in refs]
    infini.ops.qsa_union_inputs(
        *inputs, *outputs, stream=get_stream(device), implementation_index=implementation_index
    )
    for result, ref in zip(outputs, refs):
        torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)
