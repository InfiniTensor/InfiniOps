import infini.ops
import pytest

import torch
from tests.contract_checks import check_in_child
from tests.utils import get_stream

if not hasattr(infini.ops, "qsa_sparse_paged_attention"):
    pytest.skip("QSA is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("splits", [8, 64])
def test_qsa_sparse_paged_attention(device, implementation_index, splits):
    if device != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QSA requires SM80 or newer")

    q = torch.randn(3, 8, 256, device=device, dtype=torch.bfloat16)
    kv = torch.randn(2, 10, 256, 1, 256, device=device, dtype=q.dtype)
    groups = torch.randperm(639, device=device)[:512].int() * 4
    ids = torch.empty(3, 514, dtype=torch.int32, device=device)
    ids[:, :512] = groups
    ids[:, 512] = torch.tensor([1, 2048, 2051], device=device)
    ids[:, 513] = 2556
    partial = torch.empty(24, splits, 258, device=device)
    out = torch.empty_like(q)
    infini.ops.qsa_sparse_paged_attention(
        q,
        kv,
        ids,
        partial,
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )

    for i, n in enumerate([1, 2048, 2051]):
        keys = (groups[: n // 4, None] + torch.arange(4, device=device)).flatten()
        keys = torch.cat([keys, 2556 + torch.arange(n % 4, device=device)])
        k, v = kv.view(2, -1, 256)[:, keys].float()
        expected = (q[i].float() @ k.T / 16).softmax(-1) @ v
        torch.testing.assert_close(out[i].float(), expected, atol=0.001, rtol=0.005)


def test_logical_attention(device, implementation_index):
    if device != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QSA requires SM80 or newer")

    q = torch.randn(3, 8, 256, device=device, dtype=torch.bfloat16)
    k = torch.randn(3, 16, 1, 256, device=device, dtype=q.dtype)
    v = torch.randn_like(k)
    table = torch.tensor([[2, 0], [1, -1]], device=device, dtype=torch.int32)
    req = torch.tensor([0, 1, 0], device=device, dtype=torch.int32)
    ids = torch.full((3, 21), -1, device=device, dtype=torch.int32)
    ids[0, :19] = torch.arange(19, device=device)
    ids[1, [18, 19, 20]] = torch.tensor([6, 12, 23], device=device, dtype=ids.dtype)
    out = torch.empty_like(q)
    infini.ops.qsa_sparse_paged_attention(
        q,
        k,
        v,
        ids,
        table,
        req,
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )

    for i, slots in enumerate([list(range(32, 48)) + [0, 1, 2], [22, 28]]):
        keys = k.view(-1, 256)[slots].float()
        values = v.view(-1, 256)[slots].float()
        ref = (q[i].float() @ keys.T / 16).softmax(-1) @ values
        torch.testing.assert_close(out[i].float(), ref, atol=0.012, rtol=0.01)

    assert not out[2].count_nonzero()


def test_rejects_invalid_pages(device, implementation_index, request):
    if device != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires NVIDIA")

    q = torch.zeros(1, 8, 256, device=device, dtype=torch.bfloat16)
    kv = torch.zeros(1, 16, 1, 256, device=device, dtype=q.dtype)
    ids = torch.zeros(1, 1, device=device, dtype=torch.int32)

    if check_in_child(request, "Invalid paged QSA dimensions"):
        infini.ops.qsa_sparse_paged_attention(
            q,
            kv,
            kv,
            ids,
            ids.flatten(),
            ids.flatten(),
            torch.empty_like(q),
            stream=get_stream(device),
            implementation_index=implementation_index,
        )


def test_logical_pipeline(device, implementation_index):
    """Compare selected groups and attention with a dense PyTorch reference."""

    if device != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QSA requires SM80 or newer")

    if not hasattr(infini.ops, "qsa_select_paged_tokens"):
        pytest.skip("Selection was pruned")

    table = torch.arange(8, -1, -1, device=device, dtype=torch.int32)[None]
    req = torch.zeros(1, device=device, dtype=torch.int32)
    pos = torch.tensor([2130], device=device, dtype=torch.int32)
    q = torch.randn(1, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(9, 64, 1, 128, device=device, dtype=q.dtype)
    ids = torch.empty(1, 2051, device=device, dtype=torch.int32)
    infini.ops.qsa_select_paged_tokens(
        q,
        k,
        table,
        req,
        pos,
        pos + 1,
        2048,
        4,
        True,
        2131,
        False,
        ids,
        stream=get_stream(device),
    )
    groups = ids[0, :2048:4].long() // 4
    assert groups.unique().numel() == 512
    assert ids[0, -3:].tolist() == [2128, 2129, 2130]
    compressed = k[table[0].long()].reshape(-1, 128)[:532]
    scores = (q[0].float() @ compressed.float().T).relu().sum(0)
    torch.testing.assert_close(scores[groups].sum(), scores.topk(512).values.sum())
    query = torch.randn(1, 16, 256, device=device, dtype=q.dtype)
    keys = torch.randn(9, 256, 2, 256, device=device, dtype=q.dtype)
    values = torch.randn_like(keys)
    result = torch.empty_like(query)
    infini.ops.qsa_sparse_paged_attention(
        query,
        keys,
        values,
        ids,
        table,
        req,
        result,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    physical = table[0, ids[0].long() // 256] * 256 + ids[0] % 256

    for h in range(2):
        key = keys.view(-1, 2, 256)[physical.long(), h].float()
        value = values.view(-1, 2, 256)[physical.long(), h].float()
        rows = slice(8 * h, 8 * h + 8)
        ref = (query[0, rows].float() @ key.T / 16).softmax(-1) @ value
        torch.testing.assert_close(result[0, rows].float(), ref, rtol=0.01, atol=0.002)


@pytest.mark.parametrize("offset_view", ["query", "key", "value", "packed"])
def test_misaligned_storage(request, device, implementation_index, offset_view):
    if device != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QSA requires SM80 or newer")

    def storage(name, size):
        offset = int(name == offset_view)
        tensor = torch.zeros(size + offset, device=device, dtype=torch.bfloat16)[
            offset:
        ]
        assert tensor.is_contiguous()

        return tensor

    q = storage("query", 8 * 256).view(1, 8, 256)
    out = torch.empty_like(q)
    ids = torch.zeros(1, 514, device=device, dtype=torch.int32)

    if check_in_child(request, "aligned Q, K and V"):
        if offset_view == "packed":
            kv = storage("packed", 2 * 4 * 256).view(2, 1, 4, 1, 256)
            scratch = torch.empty(8, 8, 258, device=device)
            infini.ops.qsa_sparse_paged_attention(
                q,
                kv,
                ids,
                scratch,
                out,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )
        else:
            key = storage("key", 4 * 256).view(1, 4, 1, 256)
            value = storage("value", 4 * 256).view(1, 4, 1, 256)
            table = torch.zeros(1, 1, device=device, dtype=torch.int32)
            infini.ops.qsa_sparse_paged_attention(
                q,
                key,
                value,
                ids,
                table,
                table.flatten(),
                out,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )


@pytest.mark.parametrize("splits", [3, 68])
def test_invalid_nvidia_splits(request, device, implementation_index, splits):
    if device != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QSA requires SM80 or newer")

    if check_in_child(request, "multiple of four splits"):
        q = torch.zeros(1, 8, 256, device=device, dtype=torch.bfloat16)
        infini.ops.qsa_sparse_paged_attention(
            q,
            torch.zeros(2, 1, 4, 1, 256, device=device, dtype=q.dtype),
            torch.zeros(1, 514, device=device, dtype=torch.int32),
            torch.empty(8, splits, 258, device=device),
            torch.empty_like(q),
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
