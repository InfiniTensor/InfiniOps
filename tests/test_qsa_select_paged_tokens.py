import infini.ops
import pytest

import torch
from tests.contract_checks import check_in_child
from tests.utils import get_stream

if not hasattr(infini.ops, "qsa_select_paged_tokens"):
    pytest.skip("QSA is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("multimodal", [False, True])
def test_qsa_select_paged_tokens(device, implementation_index, multimodal):
    if device != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QSA requires SM80 or newer")

    n = 3075
    x = torch.randn(n, 640, device=device, dtype=torch.bfloat16)
    w = torch.zeros(128, device=device, dtype=x.dtype)
    pages = torch.randperm(13, device=device).int().view(1, -1)
    pos = torch.arange(n, device=device)
    slots = pages[0, pos // 256] * 256 + pos % 256
    cache = torch.empty(13, 256, 136, device=device, dtype=x.dtype)
    ids = torch.empty(n, 514, device=device, dtype=torch.int32)
    # Split one group across three forwards. The final token needs the
    # coordinates stored with the group's first token, even after remapping.
    coords = torch.stack([pos, pos // 5, pos % 5]) if multimodal else pos[None]
    freq = torch.arange(32, device=device)
    axes = freq % coords.size(0)
    angles = coords[axes].T.float() / (1e7 ** (freq.float() / 32))

    def rotate(t, angle):
        a, b, rest = t.to(x.dtype).split([32, 32, 64], dim=-1)
        c, s = angle.cos().to(x.dtype), angle.sin().to(x.dtype)

        return torch.cat((a * c - b * s, a * s + b * c, rest), dim=-1).float()

    for start, end in [(0, 2049), (2049, 2051), (2051, 2052), (2052, n)]:
        lengths = torch.tensor([end], device=device, dtype=torch.int32)
        offsets = torch.tensor([0, end - start], device=device, dtype=torch.int32)
        scores = torch.empty(end - start, 832, device=device)
        infini.ops.qsa_select_paged_tokens(
            x[start:end],
            w,
            w,
            coords[:, start:end].contiguous() if multimodal else pos[start:end],
            lengths,
            offsets,
            pages,
            slots[start:end],
            1e-6,
            1e7,
            False,
            cache,
            scores,
            ids[start:end],
            stream=get_stream(device),
            implementation_index=implementation_index,
        )

    def norm(t):
        t = t.float()

        return (
            (t * torch.rsqrt(t.square().mean(-1, keepdim=True) + 1e-6))
            .to(x.dtype)
            .float()
        )

    for end in (2051, 2052, n):
        count = end // 4
        q = norm(x[end - 1, :512].view(4, 128))
        k = norm(x[: count * 4, 512:].view(count, 4, 128).float().mean(1).to(x.dtype))
        q = rotate(q, angles[end - 1])
        k = rotate(k, angles[: count * 4 : 4])
        score = (q @ k.T).relu().sum(0)
        selected = ids[end - 1, :512]
        assert selected.unique().numel() == 512
        assert ids[end - 1, 512] == 2048 + end % 4
        assert torch.isin(selected, slots[: count * 4 : 4]).all()
        chosen = torch.isin(slots[: count * 4 : 4], selected)
        torch.testing.assert_close(
            score[chosen].sum(), score.topk(512).values.sum(), rtol=1e-4, atol=1e-4
        )

        if end % 4:
            assert ids[end - 1, 513] == slots[4 * count]


@pytest.mark.parametrize(
    "single,limit,prefill", [(True, None, False), (False, 2055, True)]
)
def test_logical_selection(device, implementation_index, single, limit, prefill):
    if device != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QSA requires SM80 or newer")

    q = torch.ones(2, 4, 128, dtype=torch.bfloat16, device=device)
    keys = torch.ones(9, 64, 1, 128, dtype=q.dtype, device=device)
    table = torch.arange(8, -1, -1, dtype=torch.int32, device=device).view(1, 9)
    keys[8, 0] = -1
    keys[0, 0] = 2
    req = torch.zeros(2, dtype=torch.int32, device=device)
    pos = torch.tensor([6, 2054], dtype=torch.int32, device=device)
    lengths = torch.tensor([2055], dtype=torch.int32, device=device)
    out = torch.empty(2, 2051, dtype=torch.int32, device=device)
    infini.ops.qsa_select_paged_tokens(
        q,
        keys,
        table,
        req,
        pos,
        lengths,
        2048,
        4,
        single,
        limit,
        prefill,
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    assert out[0, :7].tolist() == list(range(7))
    assert (out[0, 7:] == -1).all()
    assert sorted(out[1].tolist()) == list(range(4, 2055))


def test_rejects_invalid_budget(device, implementation_index, request):
    if device != "cuda":
        pytest.skip("Requires NVIDIA")

    q = torch.ones(1, 4, 128, device=device, dtype=torch.bfloat16)
    cache = torch.ones(1, 64, 1, 128, device=device, dtype=q.dtype)
    ids = torch.zeros(1, device=device, dtype=torch.int32)
    out = torch.empty(1, 2051, device=device, dtype=torch.int32)

    if check_in_child(request, "Invalid QSA selection metadata or budget"):
        infini.ops.qsa_select_paged_tokens(
            q,
            cache,
            ids.view(1, 1),
            ids,
            ids,
            ids,
            2048,
            0,
            False,
            None,
            False,
            out,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )


def test_prepare_only(device, implementation_index):
    if device != "cuda":
        pytest.skip("Requires NVIDIA")

    x = torch.ones(1, 640, device=device, dtype=torch.bfloat16)
    w = torch.zeros(128, device=device, dtype=x.dtype)
    cache = torch.zeros(1, 4, 136, device=device, dtype=x.dtype)
    ids = torch.zeros(1, device=device, dtype=torch.int32)
    scores = torch.full((1, 513), 9.0, device=device)
    out = torch.full((1, 514), -7, device=device, dtype=torch.int32)
    infini.ops.qsa_select_paged_tokens(
        x,
        w,
        w,
        ids.long(),
        ids + 1,
        ids,
        ids.view(1, 1),
        ids.long(),
        1e-6,
        1e7,
        True,
        cache,
        scores,
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(cache[0, 0, :128], x[0, 512:])
    assert (out == -7).all() and (scores == 9).all()


@pytest.mark.parametrize("invalid", ["token_major", "cache_offset"])
def test_invalid_fused_layout(request, device, implementation_index, invalid):
    if device != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QSA requires SM80 or newer")

    projection = torch.zeros(4, 640, device=device, dtype=torch.bfloat16)
    w = projection[0, :128]
    positions = torch.zeros(
        (4, 3) if invalid == "token_major" else (3, 4), device=device, dtype=torch.int64
    )
    offset = int(invalid == "cache_offset")
    cache = torch.empty(4 * 136 + offset, device=device, dtype=projection.dtype)[
        offset:
    ].view(1, 4, 136)
    assert cache.is_contiguous()
    slots = torch.arange(4, device=device, dtype=torch.int64)
    lengths = torch.tensor([4], device=device, dtype=torch.int32)
    offsets = torch.tensor([0, 4], device=device, dtype=torch.int32)
    table = torch.zeros(1, 1, device=device, dtype=torch.int32)
    scores = torch.empty(4, 513, device=device)
    indices = torch.empty(4, 514, device=device, dtype=torch.int32)
    pattern = (
        "positions must have shape"
        if not offset
        else "cache requires 16-byte alignment"
    )

    if check_in_child(request, pattern):
        infini.ops.qsa_select_paged_tokens(
            projection,
            w,
            w,
            positions,
            lengths,
            offsets,
            table,
            slots,
            1e-6,
            1e7,
            False,
            cache,
            scores,
            indices,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
