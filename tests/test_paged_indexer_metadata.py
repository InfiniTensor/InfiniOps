import infini.ops
import pytest
import torch

from tests.utils import get_stream


def provider(device):
    ops = getattr(infini.ops, "_deepseek_v4", None)
    if device != "mlu" or not hasattr(ops, "paged_indexer_metadata"):
        pytest.skip("requires the Cambricon paged indexer provider")
    return ops


@pytest.mark.parametrize("width", [1, 32, 34, 65, 137])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_paged_indexer_metadata(device, dtype, width):
    ops = provider(device)
    limit = width * 256
    pos = torch.tensor(
        [-2, -1, 0, 255, 256, limit - 1, limit, limit + 12], dtype=dtype, device=device
    )
    pages = torch.empty(len(pos), width, dtype=torch.int32, device=device)
    lens = torch.empty(len(pos), dtype=torch.int32, device=device)

    def run():
        ops.paged_indexer_metadata(pos, pages, lens, stream=get_stream(pos.device))

    def check():
        assert torch.equal(pages.cpu(), torch.arange(width).repeat(len(pos), 1))
        assert torch.equal(lens.cpu(), (pos.cpu().long() + 1).clamp(0, limit))

    run()
    check()
    graph = torch.mlu.MLUGraph()
    with torch.mlu.graph(graph):
        run()
    pos.add_(37)
    graph.replay()
    check()


@pytest.mark.parametrize("width", [17, 32, 34, 65])
def test_combined_sparse_index_padding(device, width):
    ops = provider(device)
    n = 5
    pages = torch.arange(n * width, dtype=torch.int32).view(n, width).flip(1)
    pages[1, 1] = -1
    positions = [0, 259, 2047, 3115, 4095]
    pos = torch.tensor(positions, dtype=torch.long, device=device)
    top = torch.arange(512, dtype=torch.int32).expand(n, -1).clone()
    top[:, 0] = -1
    top[2:, 3] = 200000
    out = torch.empty(n, 1, 640, dtype=torch.int32, device=device)
    lens = torch.empty(n, dtype=torch.int32, device=device)
    slots = torch.empty_like(lens)
    ops.combine_topk_swa_indices(
        pos,
        top.to(device),
        None,
        pages.to(device),
        n * width,
        256,
        128,
        4,
        out,
        lens,
        slots,
        stream=get_stream(pos.device),
    )

    def slot(row, index, size):
        page = int(pages[row, index // size])
        return -1 if page < 0 else page * size + index % size

    for i, p in enumerate(positions):
        count = (p + 1) // 4
        chosen = [slot(i, v, 64) for v in top[i, :count].tolist() if 0 <= v < count]
        expect = [n * width * 256 + v for v in chosen if v >= 0]
        window = [slot(i, j, 256) for j in range(max(0, p - 127), p + 1)]
        expect.extend(v for v in window if v >= 0)
        assert lens[i].item() == len(expect)
        assert out[i, 0, : len(expect)].cpu().tolist() == expect
        assert slots[i].item() == (slot(i, count - 1, 64) if (p + 1) % 4 == 0 else -1)


@pytest.mark.parametrize("n", [1, 8, 32, 49])
def test_shared_metadata_matches_local(device, n):
    ops = provider(device)
    gen = torch.Generator().manual_seed(310 + n)
    b = 34
    pos = torch.randint(4096, 7900, (n,), generator=gen).to(device)
    q = torch.randn(n, 64, 128, dtype=torch.bfloat16, generator=gen).to(device)
    cache = torch.randn(b * n, 64, 128, dtype=q.dtype, generator=gen).to(device)
    blocks = (
        torch.randperm(n * b, dtype=torch.int32, generator=gen).view(n, b).to(device)
    )
    weights = torch.randn(n, 64, dtype=q.dtype, generator=gen).to(device)
    indices = torch.empty(n, 512, dtype=torch.int32, device=device)
    lens = torch.empty(n, dtype=torch.int32, device=device)
    ref, ref_lens = torch.empty_like(indices), torch.empty_like(lens)
    table, context = torch.empty_like(blocks), torch.empty_like(lens)
    args = q, cache, weights, blocks, None, pos, 512, 128**-0.5

    def run():
        stream = get_stream(pos.device)
        ops.paged_indexer_metadata(pos, table, context, stream=stream)
        ops.masked_indexer_select_paged_kv(*args, ref, ref_lens, 4, stream=stream)
        ops.masked_indexer_select_paged_kv(
            *args, indices, lens, 4, table, context, stream=stream
        )

    run()
    graph = torch.mlu.MLUGraph()
    with torch.mlu.graph(graph):
        run()
    for _ in range(2):
        pos.add_(83)
        graph.replay()
        assert torch.equal(context.cpu(), pos.cpu() + 1)
        assert torch.equal(indices.cpu(), ref.cpu())
        assert torch.equal(lens.cpu(), ref_lens.cpu())
