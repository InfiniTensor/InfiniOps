import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("batch", [1, 4, 8, 16])
@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("combined", [False, True])
def test_pool_store_infinilm(
    batch, tokens, ratio, device, implementation_index, combined
):
    if combined and (ratio != 4 or batch > 4):
        pytest.skip(
            "Combined query and pool path is used only by small indexed batches"
        )
    if torch.device(device).type != "musa":
        pytest.skip("Moore decode specialization")
    rng = torch.Generator().manual_seed(1701 + tokens * batch + ratio)

    def rand(*shape):
        return torch.randn(*shape, generator=rng).to(device)

    rows = batch + 2
    page = 64 if ratio == 4 else 2
    capacity = 512 // ratio
    width = 1024 if ratio == 4 else 512
    pitch = (page * 584 + 575) // 576 * 576
    table = rand(512, 64)
    stream = get_stream(table.device)
    for offset in [0, 1, ratio - 2, ratio - 1, 254, 255, 256, 510]:
        starts = torch.tensor(
            [(offset + j) % 511 for j in range(batch)], dtype=torch.int32
        ).to(device)
        slots = torch.randperm(rows, generator=rng, dtype=torch.int32)[:batch]
        slots[3::5] = -1
        slots = slots.to(device)
        x = rand(batch * tokens, 2624 if ratio == 4 else 1024)
        cache = torch.full(
            (rows * capacity // page, pitch), 197, dtype=torch.uint8, device=device
        )
        expected = cache.clone()
        checks = [(cache, expected)]

        def prepare(projection, dim, dest):
            w = projection.shape[1] // 2
            count = 8 if ratio == 4 else 128
            dtype = torch.bfloat16 if dim == 512 else torch.float32
            weight = rand(dim).to(dtype)
            ape = rand(ratio, w)
            state = rand(rows, 2 * count * w + 64)
            orig = state.clone()
            checks.append((state, orig))

            def split(pool):
                return [
                    pool[:, i : i + count * w].view(rows, count, w)
                    for i in (0, count * w)
                ]

            pooled = torch.empty(batch, 1, dim, device=device, dtype=dtype)
            positions = torch.empty(batch, 1, device=device, dtype=torch.int64)
            indices = torch.empty_like(positions)
            counts = torch.empty_like(slots)
            kv, score = projection.view(batch, tokens, w * 2).chunk(2, -1)
            infini.ops._deepseek_v4.kv_compress_infinilm(
                kv,
                score,
                ape,
                starts,
                slots,
                capacity,
                *split(orig),
                pooled,
                positions,
                indices,
                counts,
                stream=stream,
            )
            infini.ops._deepseek_v4.rotary_cache_store_infinilm(
                pooled.view(batch, dim),
                weight,
                positions,
                table,
                indices.view(batch),
                1e-6,
                *dest,
                stream=stream,
            )
            return [projection, ape, weight], split(state)

        inputs, state = prepare(x[:, : 2 * width], 512, (page, expected))
        args = [*inputs, starts, slots, table, 1e-6, capacity, page, *state, cache]
        if ratio == 4:
            keys = torch.full(
                (rows * capacity, 128), 171, dtype=torch.uint8, device=device
            )
            scales = rand(rows * capacity)
            ref_keys, ref_scales = keys.clone(), scales.clone()
            checks.extend([(keys, ref_keys), (scales, ref_scales)])
            idx, idx_state = prepare(x[:, 2048:2560], 128, (ref_keys, ref_scales))
            args.extend([*idx, capacity, *idx_state, keys, scales])
        if combined:
            n = batch * tokens
            q = rand(n, 8, 512).bfloat16()
            k = rand(n, 1536).bfloat16()[:, 1024:]
            kw = rand(512).bfloat16()
            positions = torch.arange(n, dtype=torch.int64, device=device)
            iq = rand(n, 64, 128).bfloat16()
            projection = x[:, 2560:]
            factors = rand(2)
            raw = torch.full((rows, 256 * 584), 91, dtype=torch.uint8, device=device)
            packed = torch.empty(2 * batch, 64, 128, dtype=torch.uint8, device=device)
            scores = rand(2 * batch, 64)
            expected = [
                torch.empty_like(q),
                raw.clone(),
                torch.empty_like(packed),
                torch.empty_like(scores),
            ]
            infini.ops._deepseek_v4.qk_norm_rope_index_infinilm(
                q,
                k,
                kw,
                positions,
                table,
                starts,
                slots,
                iq,
                projection,
                factors,
                1e-6,
                *expected,
                stream=stream,
            )
            results = [q, raw, packed, scores]
            checks.extend(zip(results, expected))
            args.extend([[q, k, kw, positions, iq, projection, factors], results])
        infini.ops._deepseek_v4.pool_store_infinilm(
            *args, stream=stream, implementation_index=implementation_index
        )
        for i, (actual, reference) in enumerate(checks):
            assert torch.equal(
                actual.cpu().view(torch.uint8), reference.cpu().view(torch.uint8)
            ), (offset, i)
