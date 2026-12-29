"""Run on Hygon after building the optional sparse provider."""

import ctypes as ct
import os
import pytest
import torch

P = ct.c_void_p


def call(fn, shape, *tensors):
    fn.restype = ct.c_char_p
    dev = torch.cuda.current_device()
    result = fn(
        dev,
        P(torch.cuda.current_stream().cuda_stream),
        *shape,
        *(P(t.data_ptr()) if t is not None else None for t in tensors),
    )
    if result:
        raise RuntimeError(result.decode())


def check(rows, heads, width, local_only=False):
    lib = ct.CDLL(os.environ["INFINI_HCU_SPARSE_LIBRARY"])
    device = "cuda"
    bf = torch.bfloat16
    groups, size = 3, 64
    cols = (width + size - 1) // size
    pool = groups * cols * size

    def rand(*shape):
        return torch.randn(*shape, dtype=bf, device=device)

    def ids(limit, *shape):
        return torch.randint(limit, shape, dtype=torch.int, device=device)

    pages = torch.randperm(groups * cols, dtype=torch.int, device=device).view(
        groups, cols
    )
    pages[1, 0] = pages[0, 0]
    pages[2, -1] = -1
    req = ids(groups, rows)
    req[-1] = -1
    lengths = ids(width + 1, rows)
    lengths[0] = width
    lengths[1] = 0
    iq, w = rand(rows, 32, 128), rand(rows, 32)
    packed = ids(256, pool, 68).byte()
    packed[:, 64:] = ids(5, pool, 4) + 124
    y = torch.empty(rows, width, device=device)
    call(
        lib.infiniops_hcu_index_logits,
        (rows, 32, width, groups, cols, size, pool),
        iq,
        w,
        packed,
        pages,
        req,
        lengths,
        y,
    )
    codebook = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=device
    )

    def unpack(x):
        return codebook[torch.stack((x & 15, x >> 4), dim=-1).flatten(1).long()]

    key = unpack(packed[:, :64]) * torch.exp2(
        packed[:, 64:].float() - 127
    ).repeat_interleave(32, 1)
    cols_id = torch.arange(width, device=device)
    physical = pages[req.long(), cols_id[:, None] // size].T * size + cols_id % size
    valid = (req[:, None] >= 0) & (cols_id < lengths[:, None]) & (physical >= 0)
    ref = (iq.float() @ key[physical].transpose(1, 2)).relu()
    expected = (ref * w.float().unsqueeze(2)).sum(1).masked_fill(~valid, -torch.inf)
    torch.testing.assert_close(y, expected, atol=2e-4, rtol=1e-5)
    old = (
        (ref.bfloat16() * w.unsqueeze(2)).sum(1, dtype=torch.float32).bfloat16().float()
    )
    old.masked_fill_(~valid, -torch.inf)
    top = min(width, 512)
    overlap = torch.zeros_like(y, dtype=torch.bool).scatter_(
        1, y.topk(top).indices, True
    )
    matched = (
        overlap.gather(1, old.topk(top).indices) & old.topk(top).values.isfinite()
    ).sum()
    count = old.topk(top).values.isfinite().sum()
    print(
        "index",
        rows,
        width,
        "max fp32 error",
        (expected[valid] - y[valid]).abs().max().item(),
        "BF16 top overlap",
        matched.item(),
        count.item(),
    )
    k, local = (0 if local_only else 512), 300
    ix = ids(local, rows, 1, 128 + k)
    ix[:, 0, 0:60] = -1
    bank = rand(local + rows * k, 1, 512)
    physical = ids(pool + 1, rows, k) - 1
    physical[:, ::7] = -1
    packed = ids(256, pool, 288).byte()
    packed[:, 256:] = ids(50, pool, 32) + 20
    scale = (
        packed[:, 256:]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .float()
        .repeat_interleave(16, 1)
    )
    latent = unpack(packed[:, :256]) * scale
    q, sink = rand(rows, heads, 512), torch.randn(heads, device=device)
    out = torch.empty_like(q)
    call(
        lib.infiniops_hcu_sparse_prefill,
        (rows, heads, 128 + k, local, k, pool),
        q,
        bank,
        ix,
        physical,
        packed,
        sink,
        out,
    )
    if k:
        idx = ix[:, 0, 128:]
        assert torch.equal(idx < 0, physical < 0)
        torch.testing.assert_close(
            bank[idx[physical >= 0], 0].float(),
            latent[physical[physical >= 0]],
            atol=0,
            rtol=0,
        )
    kv = bank[ix[:, 0].long(), 0].float()
    logits = (q.float() @ kv.transpose(1, 2)) * 512**-0.5
    logits.masked_fill_(ix < 0, -torch.inf)
    attn = torch.cat([logits, sink[None, :, None].expand(rows, -1, -1)], -1).softmax(-1)
    expected = attn[:, :, :-1] @ kv
    diff = (out.float() - expected).norm() / expected.norm()
    print(
        "mla",
        rows,
        heads,
        k,
        "relative L2",
        diff.item(),
        "max",
        (out.float() - expected).abs().max().item(),
    )
    assert diff < 0.008


@pytest.mark.skipif(
    not os.getenv("INFINI_HCU_SPARSE_LIBRARY"), reason="requires HCU sparse provider"
)
def test_hygon_sparse_provider():
    torch.manual_seed(127)
    with torch.cuda.stream(torch.cuda.Stream()):
        check(33, 8, 132, True)
        check(127, 8, 1024)
        check(256, 8, 2048)
        check(9, 64, 68)
    torch.cuda.synchronize()


@pytest.mark.skipif(
    not os.getenv("INFINI_HCU_SPARSE_LIBRARY"), reason="requires HCU sparse provider"
)
def test_growing_index_workspace():
    """A growing prefix should not require a new segment every few steps."""
    fn = ct.CDLL(os.environ["INFINI_HCU_SPARSE_LIBRARY"]).infiniops_hcu_index_logits
    rows, heads, limit, page = 256, 32, 65536, 64
    with torch.cuda.stream(torch.cuda.Stream()):
        q = torch.ones((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
        w = torch.ones((rows, heads), dtype=q.dtype, device="cuda")
        keys = torch.full((limit, 68), 0x11, dtype=torch.uint8, device="cuda")
        keys[:, 64:] = 127  # Each packed element decodes to 0.5 at unit scale.
        pages = torch.arange(limit // page, dtype=torch.int, device="cuda")
        req = torch.zeros(rows, dtype=torch.int, device="cuda")
        lengths = torch.empty_like(req)
        out = torch.empty(rows * limit, dtype=torch.float32, device="cuda")
        before = torch.cuda.memory_stats()["num_device_alloc"]
        widths = range(8192, limit + 1, 1024)
        for width in widths:
            call(
                fn,
                (rows, heads, width, 1, pages.numel(), page, limit),
                q,
                w,
                keys,
                pages,
                req,
                lengths.fill_(width - 1),
                out,
            )
            assert out[rows * width - 2].item() == heads * 128 * 0.5
            assert out[rows * width - 1].item() == -torch.inf
        allocations = torch.cuda.memory_stats()["num_device_alloc"] - before
        # Allow small pools and allocator rounding, but not linear growth.
        assert allocations < len(widths) // 4, allocations


if __name__ == "__main__":
    test_hygon_sparse_provider()
    test_growing_index_workspace()
    print("PASS")
