import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize(
    "batch,count", [(1, 1), (2, 2), (4, 1), (4, 2), (8, 2), (16, 1), (16, 2)]
)
@pytest.mark.parametrize("inplace", [True, False])
def test_qk_norm_rope_index_infinilm(
    batch, count, inplace, device, implementation_index
):
    if torch.device(device).type != "musa":
        pytest.skip("Moore decode specialization")
    n = batch * count
    rng = torch.Generator().manual_seed(2935 + n)

    def sample(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=rng).to(dtype=dtype, device=device)

    q = sample(n, 8, 512)
    k = sample(n, 1536)[:, 1024:]
    w = sample(512)
    pos = torch.randint(0, 8192, (n,), generator=rng).to(device)
    cache = sample(8192, 64, dtype=torch.float32)
    starts = (torch.arange(batch, dtype=torch.int32) * 171 + 4095).to(device)
    slots = torch.randperm(batch, generator=rng, dtype=torch.int32)
    if batch > 1:
        slots[-1] = -1
    slots = slots.to(device)
    idx = sample(n, 64, 128)
    proj = sample(n, 2624, dtype=torch.float32)[:, -64:]
    factors = sample(2, dtype=torch.float32)
    raw = torch.full((batch, 256 * 584 + 256), 173, device=device, dtype=torch.uint8)
    packed = torch.empty((batch * 2, 64, 128), dtype=torch.uint8, device=device)
    scores = torch.empty((batch * 2, 64), dtype=torch.float32, device=device)
    qr, rr = torch.empty_like(q), raw.clone()
    ir, sr = torch.empty_like(packed), torch.empty_like(scores)
    stream = get_stream(q.device)
    infini.ops._deepseek_v4.qk_norm_rope_store_infinilm(
        q,
        k,
        w,
        pos,
        cache,
        starts,
        slots,
        1e-6,
        qr,
        rr,
        stream=stream,
    )
    infini.ops._deepseek_v4.fp8_mqa_query_infinilm(
        idx,
        pos,
        cache,
        proj,
        factors,
        batch,
        ir,
        sr,
        stream=stream,
    )
    out = q if inplace else torch.empty_like(q)
    infini.ops._deepseek_v4.qk_norm_rope_index_infinilm(
        q,
        k,
        w,
        pos,
        cache,
        starts,
        slots,
        idx,
        proj,
        factors,
        1e-6,
        out,
        raw,
        packed,
        scores,
        stream=stream,
        implementation_index=implementation_index,
    )
    for actual, expected in zip((out, raw, packed, scores), (qr, rr, ir, sr)):
        assert torch.equal(
            actual.cpu().view(torch.uint8), expected.cpu().view(torch.uint8)
        )
