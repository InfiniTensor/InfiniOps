import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize(
    "batch,count", [(1, 1), (4, 1), (4, 2), (16, 1), (16, 2), (7, 3)]
)
@pytest.mark.parametrize("inplace", [True, False])
def test_qk_norm_rope_store_infinilm(
    batch, count, inplace, device, implementation_index
):
    if torch.device(device).type != "musa":
        pytest.skip("Moore decode specialization")
    rng = torch.Generator().manual_seed(3590 + batch * 3 + count)
    n = batch * count

    def bf16(*shape):
        return torch.randn(*shape, generator=rng).bfloat16().to(device)

    q = bf16(n, 8, 512)
    key = bf16(n, 1536)[:, 1024:]
    weight = bf16(512)
    table = torch.randn(2048, 64, generator=rng).to(device)
    positions = torch.randint(2048, (n,), generator=rng).to(device)
    starts = torch.arange(batch, dtype=torch.int32) * 127 + 4095
    slots = torch.randperm(batch, generator=rng, dtype=torch.int32)
    if batch > 1:
        slots[-1] = -1
    relative = (starts[:, None] + torch.arange(count)) % 256
    physical = (slots[:, None].long() * 256 + relative).flatten().to(device)
    stream = get_stream(q.device)
    q_ref = torch.empty_like(q)
    k_ref = torch.empty((n, 512), dtype=q.dtype, device=device)
    raw_ref = torch.full(
        (batch, 256 * 584 + 256), 173, device=device, dtype=torch.uint8
    )
    raw = raw_ref.clone()
    infini.ops._deepseek_v4.qk_norm_rope_infinilm(
        q,
        key,
        weight,
        positions,
        table,
        1e-6,
        q_ref,
        k_ref,
        stream=stream,
    )
    infini.ops._deepseek_v4.mla_cache_store_infinilm(
        k_ref, physical, 256, raw_ref, stream=stream
    )
    out = q if inplace else torch.empty_like(q)
    infini.ops._deepseek_v4.qk_norm_rope_store_infinilm(
        q,
        key,
        weight,
        positions,
        table,
        starts.to(device),
        slots.to(device),
        1e-6,
        out,
        raw,
        stream=stream,
        implementation_index=implementation_index,
    )
    assert torch.equal(out.cpu(), q_ref.cpu())
    assert torch.equal(raw.cpu(), raw_ref.cpu())
