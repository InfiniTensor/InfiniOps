"""Numerical checks for paged Qwen3 attention and decoder residuals."""
import pytest
import torch

pytest.importorskip("torch_musa")
import infini.ops as ops
from tests.utils import get_stream

pytestmark = pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA required")


@pytest.mark.parametrize("batch", [1, 4, 16])
def test_qk_norm_rope_packed(batch):
    torch.manual_seed(849)
    stream = get_stream("musa")
    data = torch.randn(batch, 10, 128, device="musa").bfloat16()
    value = data[:, 9:].clone()
    q, k = data[:, :8], data[:, 8:9]
    qw, kw = torch.randn(2, 128, device="musa").bfloat16().unbind()
    pos = torch.arange(batch, device="musa", dtype=torch.int64) * 511
    phase = torch.randn(8192, 64, device="musa")
    table = torch.cat((phase.cos(), phase.sin()), dim=1).bfloat16()
    expected = []
    for x, weight in ((q, qw), (k, kw)):
        norm = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        ops.rms_norm(x, weight, 1e-6, norm, stream=stream)
        ops.rotary_embedding(pos, norm, None, table, 128, True, stream=stream)
        expected.append(norm)
    ops.fused_qk_rms_norm_rope(
        q, k, qw, kw, 1e-6, pos, table[:, :64], table[:, 64:], stream=stream
    )
    for got, ref in zip((q, k, data[:, 9:]), (*expected, value)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 4, 16, 33, 2048])
def test_residual_4096(batch):
    torch.manual_seed(147)
    stream = get_stream("musa")
    x, r = torch.randn(2, batch, 4096, device="musa").bfloat16().unbind()
    w = torch.randn(4096, device="musa").bfloat16()
    residual = (x.float() + r.float()).bfloat16()
    inverse = torch.rsqrt(residual.float().square().mean(-1, keepdim=True) + 1e-6)
    norm = (residual.float() * inverse * w.float()).bfloat16()
    ops.fused_add_rms_norm(x, r, w, 1e-6, stream=stream)
    torch.testing.assert_close(r, residual, rtol=0, atol=0)
    torch.testing.assert_close(x, norm, rtol=0.008, atol=1e-6)


@pytest.mark.parametrize("batch", [1, 4, 16, 32])
def test_router_matches_warp_path(batch):
    torch.manual_seed(924)
    x = torch.randn(batch, 128, device="musa").bfloat16()
    x[0] = 1
    if batch >= 4:
        x[1] *= 1024
        x[2] = float("nan")
        x[3, ::3] = 12

    def route(data):
        scores = torch.empty(data.size(0), 8, dtype=torch.float32, device=data.device)
        ids = torch.empty_like(scores, dtype=torch.int32)
        permutation = torch.empty_like(ids)
        ops.topk_softmax(
            data, None, None, True, scores, ids, permutation, stream=get_stream("musa")
        )
        return scores, ids, permutation

    scores, ids, permutation = route(x)
    ref_scores, ref_ids, _ = route(x.repeat(64 // batch, 1))
    torch.testing.assert_close(scores, ref_scores[:batch], atol=0, rtol=0)
    assert torch.equal(ids, ref_ids[:batch])
    expected = torch.arange(8 * batch, dtype=torch.int32).view(8, batch).T
    assert torch.equal(permutation.cpu(), expected)


@pytest.mark.parametrize("heads", [1, 4, 8])
def test_cache_store_packed_heads(heads):
    packed = torch.randn(4, 2 * heads + 8, 128, device="musa").bfloat16()
    k, v = packed[:, 8 : 8 + heads], packed[:, 8 + heads :]
    slots = torch.tensor([0, -1, 255, 258], device="musa", dtype=torch.int64)
    scale = torch.ones((), device="musa")
    empty = torch.zeros(2, 256, heads, 128, dtype=k.dtype, device=k.device)
    kc, vc = empty.clone(), empty.clone()
    ops.reshape_and_cache_flash(
        k, v, slots, scale, scale, "auto", kc, vc, stream=get_stream("musa")
    )
    for data, cache in [(k, kc), (v, vc)]:
        expected = empty.clone()
        expected[0, 0] = data[0]
        expected[0, 255] = data[2]
        expected[1, 2] = data[3]
        assert torch.equal(cache, expected)


@pytest.mark.parametrize("batch", [1, 4, 16])
def test_fused_qk_norm_rope_cache(batch):
    torch.manual_seed(827)
    stream = get_stream("musa")
    data = torch.randn(batch, 10, 128, device="musa").bfloat16()
    ref = data.clone()
    qw, kw = torch.randn(2, 128, device="musa").bfloat16().unbind()
    pos = torch.arange(batch, device="musa", dtype=torch.int64) * 417
    phase = torch.randn(8192, 64, device="musa")
    table = torch.cat((phase.cos(), phase.sin()), dim=1).bfloat16()
    slots = torch.tensor(
        [255, -1, 256, 4, 1001, 600, 34, 511, 768, 3, 88, 42, 94, 706, 7, 310][:batch],
        device="musa", dtype=torch.int64,
    )
    caches = torch.randn(2, 4, 256, 1, 128, device="musa").bfloat16()
    expected = caches.clone()
    scale = torch.ones((), device="musa")
    common = (qw, kw, 1e-6, pos, table[:, :64], table[:, 64:])
    ops.fused_qk_rms_norm_rope(ref[:, :8], ref[:, 8:9], *common, stream=stream)
    ops.reshape_and_cache_flash(
        ref[:, 8:9], ref[:, 9:], slots, scale, scale, "auto",
        expected[0], expected[1], stream=stream,
    )
    ops.fused_qk_rms_norm_rope_cache(
        data[:, :8], data[:, 8:9], *common, data[:, 9:], slots,
        caches[0], caches[1], stream=stream,
    )
    assert torch.equal(data, ref)
    assert torch.equal(caches, expected)


@pytest.mark.parametrize("batch,width", [(255, 4096), (256, 4096), (256, 8192)])
def test_residual_packed_rows(batch, width):
    torch.manual_seed(309)
    x, r = torch.randn(2, batch, width + 8, device="musa").bfloat16().unbind()
    w = torch.randn(width, device="musa").bfloat16()
    x_guard, r_guard = x[:, width:].clone(), r[:, width:].clone()
    a, b = x[:, :width], r[:, :width]
    rounded = (a.float() + b.float()).bfloat16()
    inv = torch.rsqrt(rounded.float().square().mean(-1, keepdim=True) + 1e-6)
    expected = (rounded.float() * inv * w.float()).bfloat16()
    ops.fused_add_rms_norm(a, b, w, 1e-6, stream=get_stream("musa"))
    torch.testing.assert_close(a, expected, rtol=0.008, atol=1e-6)
    torch.testing.assert_close(b, rounded, rtol=0, atol=0)
    assert torch.equal(x_guard, x[:, width:]) and torch.equal(r_guard, r[:, width:])
