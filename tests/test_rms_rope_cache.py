import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize(
    "rows,stride", [(1, 512), (4, 2304), (8, 4096), (16, 3072), (32, 4608), (65, 3072)]
)
@pytest.mark.parametrize("index_type", [torch.int32, torch.int64])
def test_rms_rope_cache(device, rows, stride, index_type):
    ops = getattr(infini.ops, "_deepseek_v4", None)
    if device != "mlu" or not hasattr(ops, "rms_rope_cache"):
        pytest.skip("requires the Cambricon fused KV provider")
    gen = torch.Generator().manual_seed(928 + rows)
    x = torch.randn(rows, stride, generator=gen, dtype=torch.bfloat16).to(device)[
        :, -512:
    ]
    weight = torch.randn(512, generator=gen, dtype=torch.bfloat16).to(device)
    phase = torch.randn(2048, 32, generator=gen)
    table = torch.cat((phase.cos(), phase.sin()), 1).bfloat16().to(device)
    pos = torch.randint(2048, (rows,), generator=gen).to(device)
    slots = torch.randperm(512, generator=gen, dtype=index_type)[:rows].clone()
    if rows > 1:
        slots[0] = -1
    slots = slots.to(device)
    ref = torch.zeros(2, 256, 512, dtype=x.dtype, device=device)
    out = torch.zeros_like(ref)
    norm = torch.empty(rows, 512, dtype=x.dtype, device=device)
    rot = norm[:, 448:].view(rows, 1, 64)

    def run():
        stream = get_stream(x.device)
        infini.ops.rms_norm(x, weight, 1e-6, norm, stream=stream)
        infini.ops.rotary_embedding(
            pos, rot, None, table, 64, False, 0, False, stream=stream
        )
        ops.scatter_paged_kv_cache(norm, slots, ref, stream=stream)
        ops.rms_rope_cache(x, weight, pos, table, slots, 1e-6, out, stream=stream)

    run()
    assert torch.equal(ref.cpu(), out.cpu())
    graph = torch.mlu.MLUGraph()
    with torch.mlu.graph(graph):
        run()
    pos.add_(19).remainder_(2048)
    graph.replay()
    assert torch.equal(ref.cpu(), out.cpu())
