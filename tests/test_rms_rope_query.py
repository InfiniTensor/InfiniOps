import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("rows", [1, 4, 8, 16, 32, 48, 65, 128])
def test_rms_rope_query(device, rows):
    ops = getattr(infini.ops, "_deepseek_v4", None)
    if device != "mlu" or not hasattr(ops, "rms_rope_query"):
        pytest.skip("requires the Cambricon fused query provider")
    gen = torch.Generator().manual_seed(413 + rows)
    x = torch.randn(rows * 8, 512, generator=gen, dtype=torch.bfloat16).to(device)
    weight = torch.randn(512, generator=gen, dtype=torch.bfloat16).to(device)
    phase = torch.randn(8192, 32, generator=gen)
    table = torch.cat((phase.cos(), phase.sin()), 1).bfloat16().to(device)
    pos = torch.randint(8192, (rows,), generator=gen).to(device)
    ref = torch.zeros_like(x)
    out = torch.zeros_like(x)
    rot = ref.view(rows, 8, 512)[:, :, 448:]

    def run():
        stream = get_stream(x.device)
        infini.ops.rms_norm(x, weight, 1e-6, ref, stream=stream)
        infini.ops.rotary_embedding(
            pos, rot, None, table, 64, False, 0, False, stream=stream
        )
        ops.rms_rope_query(x, weight, pos, table, 1e-6, out, stream=stream)

    run()
    assert torch.equal(ref.cpu(), out.cpu())
    graph = torch.mlu.MLUGraph()
    with torch.mlu.graph(graph):
        run()
    pos.add_(97).remainder_(8192)
    graph.replay()
    assert torch.equal(ref.cpu(), out.cpu())
