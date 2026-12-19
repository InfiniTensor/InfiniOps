import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 7, 8, 15, 16])
def test_speculative_prepare_single_draft(device, batch):
    if device != "npu":
        pytest.skip("Ascend single-draft preparation")

    slots = torch.arange(2 * batch, dtype=torch.int64, device=device) + 41
    inputs = torch.zeros_like(slots)
    targets = torch.zeros_like(slots)
    masked = torch.empty_like(slots)
    selected = torch.empty(batch, dtype=torch.int32, device=device)

    def prepare():
        infini.ops._deepseek_v4.speculative_prepare_single_draft(
            slots, inputs, targets, masked, selected, stream=get_stream(inputs.device)
        )

    def check(phase, run):
        rows = torch.arange(batch)
        drafts = torch.where((rows + phase) % 3 == 2, -1, rows + 101)
        # A matching invalid draft must never retain its KV slot.
        verified = drafts + ((rows + phase) % 3 == 1)
        inputs[1::2].copy_(drafts)
        targets[::2].copy_(verified)
        torch.npu.synchronize()
        run()
        torch.npu.synchronize()
        accepted = (drafts >= 0) & (drafts == verified)
        expected = slots.cpu()
        expected[1::2].masked_fill_(~accepted, -1)
        torch.testing.assert_close(masked.cpu(), expected)
        torch.testing.assert_close(selected.cpu(), (2 * rows + accepted).int())

    check(0, prepare)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        prepare()
    for phase in (1, 2, 0):
        check(phase, graph.replay)
