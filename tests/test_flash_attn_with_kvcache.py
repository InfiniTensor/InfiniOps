import math
from contextlib import nullcontext

import infini.ops
import pytest
import torch

from tests.utils import get_stream, cuda_family_platform

if not hasattr(infini.ops, "FlashAttnWithKvcache"):
    pytest.skip(
        "`FlashAttnWithKvcache` is not available on this platform",
        allow_module_level=True,
    )


def _get_flash_attn():
    return pytest.importorskip("flash_attn")


def _reference_decode(q, k_cache, v_cache, cache_seqlens, block_table=None, scale=None):
    scale = q.size(-1) ** -0.5 if scale is None else scale
    group_size = q.size(2) // k_cache.size(2)
    outputs = []

    for batch, length in enumerate(cache_seqlens):
        if block_table is None:
            key = k_cache[batch, :length]
            value = v_cache[batch, :length]
        else:
            blocks = block_table[batch].cpu().long()
            key = k_cache[blocks].flatten(0, 1)[:length]
            value = v_cache[blocks].flatten(0, 1)[:length]

        key = key.repeat_interleave(group_size, dim=1)
        value = value.repeat_interleave(group_size, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q[batch].float(), key.float())
        probs = torch.softmax(scores * scale, dim=-1)
        outputs.append(torch.einsum("hqk,khd->qhd", probs, value.float()))

    return torch.stack(outputs).to(q.dtype)


@pytest.mark.parametrize("cache_seqlens_kind", ("tensor", "scalar"))
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 2e-2, 2e-2),
    ),
)
def test_flash_attn_with_kvcache_ascend_dense(
    cache_seqlens_kind, dtype, device, implementation_index, rtol, atol
):
    if device != "npu":
        pytest.skip("this test covers the Ascend provider")

    batch_size, cache_size = 2, 16
    num_heads, num_kv_heads, head_size = 4, 2, 64
    q = torch.randn((batch_size, 1, num_heads, head_size), dtype=dtype, device=device)
    k_cache = torch.randn(
        (batch_size, cache_size, num_kv_heads, head_size),
        dtype=dtype,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    lengths = (5, 13) if cache_seqlens_kind == "tensor" else (5, 5)
    cache_seqlens = (
        torch.tensor(lengths, dtype=torch.int32, device=device)
        if cache_seqlens_kind == "tensor"
        else lengths[0]
    )
    expected = _reference_decode(q, k_cache, v_cache, lengths, scale=0.125)
    actual = torch.empty_like(q)

    infini.ops.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        None,
        None,
        None,
        None,
        cache_seqlens,
        None,
        None,
        None,
        None,
        0.125,
        True,
        (-1, -1),
        0.0,
        True,
        0,
        False,
        actual,
        None,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def test_flash_attn_with_kvcache_ascend_paged(device, implementation_index):
    if device != "npu":
        pytest.skip("this test covers the Ascend provider")

    batch_size, page_size = 2, 256
    num_heads, num_kv_heads, head_size = 4, 2, 64
    q = torch.randn(
        (batch_size, 1, num_heads, head_size),
        dtype=torch.float16,
        device=device,
    )
    k_cache = torch.randn(
        (4, page_size, num_kv_heads, head_size),
        dtype=torch.float16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    lengths = (130, 300)
    cache_seqlens = torch.tensor(lengths, dtype=torch.int32, device=device)
    block_table = torch.tensor(((0, 1), (2, 3)), dtype=torch.int32, device=device)
    expected = _reference_decode(q, k_cache, v_cache, lengths, block_table=block_table)
    actual = torch.empty_like(q)

    infini.ops.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        None,
        None,
        None,
        None,
        cache_seqlens,
        None,
        None,
        block_table,
        None,
        None,
        True,
        (-1, -1),
        0.0,
        True,
        0,
        False,
        actual,
        None,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_flash_attn_with_kvcache_ascend_paged_bf16_mha(device, implementation_index):
    if device != "npu":
        pytest.skip("this test covers the Ascend provider")

    batch_size, page_size = 2, 256
    num_heads = num_kv_heads = 4
    head_size = 64
    q = torch.randn(
        (batch_size, 1, num_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    k_cache = torch.randn(
        (4, page_size, num_kv_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    lengths = (130, 300)
    cache_seqlens = torch.tensor(lengths, dtype=torch.int32, device=device)
    block_table = torch.tensor(((0, 1), (2, 3)), dtype=torch.int32, device=device)
    expected = _reference_decode(
        q, k_cache, v_cache, lengths, block_table=block_table, scale=0.125
    )
    actual = torch.empty_like(q)

    infini.ops.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        None,
        None,
        None,
        None,
        cache_seqlens,
        None,
        None,
        block_table,
        None,
        0.125,
        True,
        (-1, -1),
        0.0,
        True,
        0,
        False,
        actual,
        None,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_flash_attn_with_kvcache_ascend_non_default_stream(
    device, implementation_index
):
    if device != "npu":
        pytest.skip("this test covers the Ascend provider")

    q = torch.randn((2, 1, 4, 64), dtype=torch.float16, device=device)
    k_cache = torch.randn((2, 8, 2, 64), dtype=torch.float16, device=device)
    v_cache = torch.randn_like(k_cache)
    expected = _reference_decode(q, k_cache, v_cache, (8, 8))
    actual = torch.empty_like(q)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())

    infini.ops.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        actual,
        stream=stream.npu_stream,
        implementation_index=implementation_index,
    )

    stream.synchronize()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("cache_seqlens_kind", ("tensor", "scalar"))
@pytest.mark.parametrize("append_kv", (False, True))
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 2e-2, 2e-2),
    ),
)
def test_flash_attn_with_kvcache_dense(
    cache_seqlens_kind,
    append_kv,
    dtype,
    device,
    implementation_index,
    rtol,
    atol,
):
    if device not in ("cuda", "musa", "mlu"):
        pytest.skip(
            "FlashAttention FA2 requires the NVIDIA, Moore, or Cambricon backend"
        )
    if device == "cuda" and implementation_index == 0:
        pytest.skip("Native CUDA-family provider supports paged decode only")
    if device == "musa" and implementation_index != 16:
        pytest.skip("dense attention requires the Mate linked provider")

    batch_size, cache_size = 2, 16
    num_heads, num_kv_heads, head_size = 4, 2, 64
    q = torch.randn((batch_size, 2, num_heads, head_size), dtype=dtype, device=device)
    k_cache = torch.randn(
        (batch_size, cache_size, num_kv_heads, head_size),
        dtype=dtype,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    k = (
        torch.randn(
            (batch_size, 2, num_kv_heads, head_size),
            dtype=dtype,
            device=device,
        )
        if append_kv
        else None
    )
    v = torch.randn_like(k) if k is not None else None
    cache_seqlens = (
        torch.full((batch_size,), 5, dtype=torch.int32, device=device)
        if cache_seqlens_kind == "tensor"
        else 5
    )
    expected_k_cache = k_cache.clone()
    expected_v_cache = v_cache.clone()
    actual_k_cache = k_cache.clone()
    actual_v_cache = v_cache.clone()
    if device in ("musa", "mlu"):
        expected, expected_softmax_lse = _reference_flash_attn_with_kvcache(
            q,
            expected_k_cache,
            expected_v_cache,
            k,
            v,
            cache_seqlens=cache_seqlens,
            softmax_scale=0.125,
            causal=True,
            window_size=(4, 0),
        )
    else:
        expected, expected_softmax_lse = _get_flash_attn().flash_attn_with_kvcache(
            q,
            expected_k_cache,
            expected_v_cache,
            k,
            v,
            cache_seqlens=cache_seqlens,
            softmax_scale=0.125,
            causal=True,
            window_size=(4, 0),
            num_splits=1,
            return_softmax_lse=True,
        )
    actual = torch.empty_like(q)
    actual_softmax_lse = torch.empty(
        (q.size(0), q.size(2), q.size(1)),
        dtype=torch.float32,
        device=q.device,
    )

    infini.ops.flash_attn_with_kvcache(
        q,
        actual_k_cache,
        actual_v_cache,
        k,
        v,
        None,
        None,
        cache_seqlens,
        None,
        None,
        None,
        None,
        0.125,
        True,
        (4, 0),
        0.0,
        True,
        1,
        True,
        actual,
        actual_softmax_lse,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        actual_softmax_lse,
        expected_softmax_lse,
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(actual_k_cache, expected_k_cache, rtol=0, atol=0)
    torch.testing.assert_close(actual_v_cache, expected_v_cache, rtol=0, atol=0)


@pytest.mark.iluvatar
def test_iluvatar_ordered_gqa_decode(tmp_path, device, implementation_index):
    if (
        device != "cuda"
        or implementation_index != 0
        or cuda_family_platform(infini.ops.FlashAttnWithKvcache) != "iluvatar"
    ):
        pytest.skip("requires native Iluvatar paged decode")

    # The Python binding does not supply the workspace required by ordered GQA.
    from tests.test_cpp_api import _compile_cpp, _run

    binary = _compile_cpp(tmp_path, "ordered_gqa", _ORDERED_GQA_SOURCE)
    if "legacy decode" in _run([str(binary)]).stdout:
        pytest.skip("ordered GQA requires an IVCore11 build")


_ORDERED_GQA_SOURCE = r"""
#include <infini/ops.h>
#include <infini/rt/device_guard.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <memory>
#include <tuple>

namespace rt = infini::rt::runtime;
void Check(rt::Error status) { assert(status == rt::kSuccess); }

int main() {
  using namespace infini::ops;
  const Device device{Device::Type::kIluvatar, 0};
  infini::rt::DeviceGuard guard{device.type(), device.index(), true};
  std::vector<std::unique_ptr<void, decltype(&rt::Free)>> buffers;
  auto allocate = [&](size_t bytes) {
    void* ptr{};
    Check(rt::Malloc(&ptr, bytes));
    buffers.emplace_back(ptr, rt::Free);
    return ptr;
  };

  // Back unused (-1) page IDs with a poisoned guard page.
  constexpr int page = 256 * 128;
  std::vector<uint16_t> values(81 * page);
  std::fill_n(values.begin(), page, 0x7fc0);
  for (int i = 0; i < 80; ++i) values[(i + 1) * page + i] = BFloat16::FromFloat(1.f).bits;
  auto* cache = static_cast<uint16_t*>(allocate(values.size() * 2));
  Check(rt::Memcpy(cache, values.data(), values.size() * 2, rt::kMemcpyHostToDevice));

  using Output = std::array<uint16_t, 4 * 128>;
  const auto bf = DataType::kBFloat16;
  Tensor q(allocate(sizeof(Output)), {1, 1, 4, 128}, bf, device);
  Tensor out(allocate(sizeof(Output)), q.shape(), bf, device);
  Tensor kv(cache + page, {80, 256, 1, 128}, bf, device);
  Check(rt::Memset(q.data(), 0, sizeof(Output)));
  using Metadata = std::array<int32_t, 81>;
  auto* meta = static_cast<int32_t*>(allocate(sizeof(Metadata)));
  std::optional<Tensor> length{Tensor(meta, {1}, DataType::kInt32, device)};
  std::optional<Tensor> table{Tensor(meta + 1, {1, 80}, DataType::kInt32, device)};
  const std::optional<Tensor> none;
  const auto args = std::make_tuple(
      q, kv, kv, none, none, none, none, length, none, none, table, none,
      std::optional<double>{}, true, std::vector<int64_t>{-1, -1}, 0., true,
      int64_t{0}, false, out, none);
  auto op = std::apply([](const auto&... a) {
    Config config;
    config.set_implementation_index(0);
    return FlashAttnWithKvcache::Make(config, a...);
  }, args);
  const auto bytes = op->workspace_size_in_bytes();
  // Four heads, eight splits, each with a 128-element accumulator, max and sum.
  constexpr size_t score_offset = 4 * 8 * (128 + 2);
  constexpr size_t capacity = 80 * 256;
  if (bytes < (score_offset + 4 * capacity) * sizeof(float)) {
    std::puts("legacy decode");
    return 0;
  }
  rt::Stream stream{};
  Check(rt::StreamCreate(&stream));
  auto* workspace = static_cast<float*>(allocate(bytes));
  Check(rt::MemsetAsync(workspace, 0xff, bytes, stream));
  op->set_stream(stream);
  op->set_workspace(workspace);
  op->set_workspace_size_in_bytes(bytes);

  // Zero Q gives each page's first token BF16 weight 1/n in its own channel.
  constexpr int sizes[] = {8193, 0, 1, 256, 257, 16384};
  Metadata inputs[std::size(sizes)];
  Output actual[std::size(sizes)], expected[std::size(sizes)]{};
  for (size_t i = 0; i < std::size(sizes); ++i) {
    inputs[i].fill(-1);
    inputs[i][0] = sizes[i];
    for (int p = 0; p * 256 < sizes[i]; ++p) {
      const int id = (37 * p + 19) % 80;
      inputs[i][1 + p] = id;
      const auto weight = BFloat16::FromFloat(1.f / sizes[i]);
      for (int h = 0; h < 4; ++h) expected[i][128 * h + id] = weight.bits;
    }
    Check(rt::MemcpyAsync(meta, inputs[i].data(), sizeof(Metadata),
                          rt::kMemcpyHostToDevice, stream));
    std::apply(*op, args);
    Check(rt::MemcpyAsync(actual[i].data(), out.data(), sizeof(Output),
                          rt::kMemcpyDeviceToHost, stream));
  }
  // Only ordered GQA writes scores beyond the legacy split workspace.
  float score;
  const auto* last_head = workspace + score_offset + 3 * capacity;
  Check(rt::MemcpyAsync(&score, last_head, sizeof(score), rt::kMemcpyDeviceToHost, stream));
  Check(rt::StreamSynchronize(stream));
  assert(score == 0.f);
  for (size_t i = 0; i < std::size(sizes); ++i) assert(actual[i] == expected[i]);
  Check(rt::StreamDestroy(stream));
}
"""


@pytest.mark.smoke
@pytest.mark.parametrize("other_device", [False, True])
def test_flash_attn_with_kvcache_paged(device, implementation_index, other_device):
    if other_device and (
        device != "cuda"
        or implementation_index != 0
        or cuda_family_platform(infini.ops.FlashAttnWithKvcache) != "mars"
        or torch.cuda.device_count() < 2
    ):
        pytest.skip("requires two Mars devices and the native provider")

    if device not in ("cuda", "musa", "mlu"):
        pytest.skip(
            "FlashAttention FA2 requires the NVIDIA, Moore, or Cambricon backend"
        )
    if (
        device == "cuda"
        and cuda_family_platform(infini.ops.FlashAttnWithKvcache) == "kunlun"
        and implementation_index == 0
    ):
        pytest.skip("kunlun vendor paged-attention contract under verification (021)")

    batch_size, page_size = 2, 256
    num_heads, num_kv_heads, head_size = 4, 2, 64
    q = torch.randn(
        (batch_size, 1, num_heads, head_size),
        dtype=torch.float16,
        device=device,
    )
    k_cache = torch.randn(
        (4, page_size, num_kv_heads, head_size),
        dtype=torch.float16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    cache_seqlens = torch.tensor((130, 300), dtype=torch.int32, device=device)
    block_table = torch.tensor(((0, 1), (2, 3)), dtype=torch.int32, device=device)
    if device in ("musa", "mlu") or (device == "cuda" and implementation_index == 0):
        expected, _ = _reference_flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            block_table=block_table,
            causal=True,
        )
    else:
        expected = _get_flash_attn().flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            block_table=block_table,
            causal=True,
        )
    actual = torch.empty_like(q)

    stream = get_stream(q.device)
    if other_device:
        caller = (q.device.index + 1) % torch.cuda.device_count()
    with torch.cuda.device(caller) if other_device else nullcontext():
        infini.ops.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            None,
            None,
            None,
            None,
            cache_seqlens,
            None,
            None,
            block_table,
            None,
            None,
            True,
            (-1, -1),
            0.0,
            True,
            0,
            False,
            actual,
            None,
            stream=stream,
            implementation_index=implementation_index,
        )
        if other_device:
            assert torch.cuda.current_device() == caller

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_flash_attn_with_kvcache_scalar_seqlens_with_cache_batch_idx(
    device, implementation_index
):
    if device not in ("cuda", "mlu"):
        pytest.skip("FlashAttention FA2 requires the NVIDIA or Cambricon backend")
    if device == "cuda" and implementation_index == 0:
        pytest.skip("Native CUDA-family provider requires tensor cache lengths")

    q = torch.randn((2, 1, 4, 60), dtype=torch.float16, device=device)
    k_cache = torch.randn((3, 8, 2, 60), dtype=torch.float16, device=device)
    v_cache = torch.randn_like(k_cache)
    cache_batch_idx = torch.tensor((2, 0), dtype=torch.int32, device=device)
    # Dao's scalar wrapper sizes by cache batch, so use the query-batch tensor
    # expected by its C++ kernel when `cache_batch_idx` remaps a smaller batch.
    if device == "mlu":
        expected, _ = _reference_flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=5,
            cache_batch_idx=cache_batch_idx,
        )
    else:
        expected = _get_flash_attn().flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=torch.full((q.size(0),), 5, dtype=torch.int32, device=device),
            cache_batch_idx=cache_batch_idx,
        )
    actual = torch.empty_like(q)

    infini.ops.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        None,
        None,
        None,
        None,
        5,
        cache_batch_idx,
        None,
        None,
        None,
        None,
        False,
        (-1, -1),
        0.0,
        True,
        0,
        False,
        actual,
        None,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_flash_attn_with_kvcache_defaults(device, implementation_index):
    if device not in ("cuda", "mlu"):
        pytest.skip("FlashAttention FA2 requires the NVIDIA or Cambricon backend")
    if device == "cuda" and implementation_index == 0:
        pytest.skip("Native CUDA-family provider supports paged decode only")

    q = torch.randn((2, 1, 4, 64), dtype=torch.float16, device=device)
    k_cache = torch.randn((2, 8, 2, 64), dtype=torch.float16, device=device)
    v_cache = torch.randn_like(k_cache)
    if device == "mlu":
        expected, _ = _reference_flash_attn_with_kvcache(q, k_cache, v_cache)
    else:
        expected = _get_flash_attn().flash_attn_with_kvcache(q, k_cache, v_cache)
    actual = torch.empty_like(q)

    infini.ops.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        actual,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_flash_attn_with_kvcache_non_default_stream(device, implementation_index):
    if device == "cuda":
        accelerator = torch.cuda
        stream_attribute = "cuda_stream"
    elif device == "mlu":
        accelerator = torch.mlu
        stream_attribute = "mlu_stream"
    elif device == "musa" and implementation_index == 16:
        accelerator = torch.musa
        stream_attribute = "musa_stream"
    else:
        pytest.skip("stream coverage requires an accelerator backend")
    if device == "cuda" and implementation_index == 0:
        pytest.skip("Native CUDA-family provider supports paged decode only")

    q = torch.randn((2, 1, 4, 64), dtype=torch.float16, device=device)
    k_cache = torch.randn((2, 8, 2, 64), dtype=torch.float16, device=device)
    v_cache = torch.randn_like(k_cache)
    if device in ("musa", "mlu"):
        expected, _ = _reference_flash_attn_with_kvcache(q, k_cache, v_cache)
    else:
        expected = _get_flash_attn().flash_attn_with_kvcache(q, k_cache, v_cache)
    actual = torch.empty_like(q)
    stream = accelerator.Stream()
    stream.wait_stream(accelerator.current_stream())

    infini.ops.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        actual,
        stream=getattr(stream, stream_attribute),
        implementation_index=implementation_index,
    )

    stream.synchronize()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("head_dim", (64, 128))
@pytest.mark.parametrize(
    "dtype, rtol, atol",
    (
        (torch.float16, 1e-2, 1e-2),
        (torch.bfloat16, 2e-2, 2e-2),
    ),
)
@pytest.mark.parametrize("num_kv_heads", (2, 4))
@pytest.mark.parametrize("implementation_index", (8,))
def test_flash_attn_with_kvcache_paged_moore_decode_matrix(
    device, implementation_index, num_kv_heads, head_dim, dtype, rtol, atol
):
    if device != "musa":
        pytest.skip("paged decode matrix requires the Moore backend")

    cache_seqlens = (1, 255, 256, 257)
    batch_size = len(cache_seqlens)
    num_heads = 4
    page_size = 256
    q = torch.randn(
        (batch_size, 1, num_heads, head_dim + 5), dtype=dtype, device=device
    )[..., :head_dim]
    k_cache = torch.randn(
        (5, page_size, num_kv_heads, head_dim + 7), dtype=dtype, device=device
    )[..., :head_dim]
    v_cache = torch.randn(
        (5, page_size, num_kv_heads, head_dim + 11), dtype=dtype, device=device
    )[..., :head_dim]
    block_table = torch.tensor(
        ((3, -1), (1, -1), (4, -1), (2, 0)),
        dtype=torch.int32,
        device=device,
    )
    cache_seqlens_tensor = torch.tensor(cache_seqlens, dtype=torch.int32, device=device)
    alibi_slopes = torch.linspace(
        0.01, 0.04, num_heads, dtype=torch.float32, device=device
    )
    out = torch.full(
        (batch_size, 1, num_heads, head_dim + 13),
        math.nan,
        dtype=dtype,
        device=device,
    )[..., :head_dim]
    k_before = k_cache.clone()
    v_before = v_cache.clone()

    expected, _ = _reference_flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens_tensor,
        block_table=block_table,
        softmax_scale=0.125,
        causal=True,
        alibi_slopes=alibi_slopes,
    )

    infini.ops.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        None,
        None,
        None,
        None,
        cache_seqlens_tensor,
        None,
        None,
        block_table,
        alibi_slopes,
        0.125,
        True,
        (-1, -1),
        0.0,
        True,
        0,
        False,
        out,
        None,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(k_cache, k_before, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_before, rtol=0, atol=0)


@pytest.mark.parametrize("implementation_index", (8,))
def test_flash_attn_with_kvcache_paged_moore_uses_stream_and_current_metadata(
    device, implementation_index
):
    if device != "musa":
        pytest.skip("paged stream metadata coverage requires the Moore backend")

    accelerator = torch.musa
    head_dim = 64
    q = torch.randn((2, 1, 4, head_dim), dtype=torch.float16, device=device)
    k_cache = torch.randn((3, 256, 2, head_dim), dtype=torch.float16, device=device)
    v_cache = torch.randn_like(k_cache)
    block_table = torch.tensor(((2, -1), (1, 0)), dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor((0, 257), dtype=torch.int32, device=device)
    out = torch.full_like(q, math.nan)
    expected, _ = _reference_flash_attn_with_kvcache(
        q[1:],
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens[1:],
        block_table=block_table[1:],
        causal=True,
    )
    expected = expected.cpu()
    updated_block_table = torch.tensor(
        ((0, -1), (2, -1)), dtype=torch.int32, device=device
    )
    updated_cache_seqlens = torch.tensor((1, 256), dtype=torch.int32, device=device)
    updated_expected, _ = _reference_flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=updated_cache_seqlens,
        block_table=updated_block_table,
        causal=True,
    )
    updated_expected = updated_expected.cpu()
    accelerator.synchronize()

    stream = accelerator.Stream()
    stream.wait_stream(accelerator.current_stream())

    # Keep the current stream busy after the target dependency is recorded. A
    # provider that ignores the raw stream then leaves output untouched at target sync.
    accelerator._sleep(50_000_000)
    try:
        infini.ops.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            None,
            None,
            None,
            None,
            cache_seqlens,
            None,
            None,
            block_table,
            None,
            None,
            True,
            (-1, -1),
            0.0,
            True,
            0,
            False,
            out,
            None,
            stream=stream.musa_stream,
            implementation_index=implementation_index,
        )

        stream.synchronize()
        with accelerator.stream(stream):
            actual = out.cpu()
        torch.testing.assert_close(actual[1], expected[0], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(
            actual[0], torch.zeros_like(actual[0]), rtol=0, atol=0
        )

        with accelerator.stream(stream):
            cache_seqlens.copy_(updated_cache_seqlens)
            block_table.copy_(updated_block_table)
            out.fill_(math.nan)
        infini.ops.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            None,
            None,
            None,
            None,
            cache_seqlens,
            None,
            None,
            block_table,
            None,
            None,
            True,
            (-1, -1),
            0.0,
            True,
            0,
            False,
            out,
            None,
            stream=stream.musa_stream,
            implementation_index=implementation_index,
        )

        stream.synchronize()
        with accelerator.stream(stream):
            updated_actual = out.cpu()
        torch.testing.assert_close(
            updated_actual, updated_expected, rtol=1e-2, atol=1e-2
        )
    finally:
        accelerator.synchronize()


def _reference_flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    cache_seqlens=None,
    cache_batch_idx=None,
    block_table=None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    alibi_slopes=None,
):
    batch_size, query_length, num_heads, _ = q.shape
    if cache_seqlens is None:
        lengths = [k_cache.size(1)] * batch_size
    elif isinstance(cache_seqlens, int):
        lengths = [cache_seqlens] * batch_size
    else:
        lengths = cache_seqlens.cpu().tolist()
    cache_rows = (
        list(range(batch_size))
        if cache_batch_idx is None
        else cache_batch_idx.cpu().tolist()
    )
    append_length = 0 if k is None else k.size(1)

    outputs = []
    softmax_lses = []
    for batch in range(batch_size):
        length = lengths[batch]
        if k is not None:
            row = cache_rows[batch]
            k_cache[row, length : length + append_length].copy_(k[batch])
            v_cache[row, length : length + append_length].copy_(v[batch])
        length += append_length

        if block_table is None:
            row = cache_rows[batch]
            k_seq = k_cache[row, :length]
            v_seq = v_cache[row, :length]
        else:
            page_size = k_cache.size(1)
            block_count = (length + page_size - 1) // page_size
            blocks = block_table[batch, :block_count].cpu().tolist()
            k_seq = torch.cat(tuple(k_cache[index] for index in blocks))[:length]
            v_seq = torch.cat(tuple(v_cache[index] for index in blocks))[:length]

        q_seq = q[batch].transpose(0, 1)
        k_seq = k_seq.transpose(0, 1)
        v_seq = v_seq.transpose(0, 1)
        groups = num_heads // k_seq.size(0)
        k_seq = k_seq.repeat_interleave(groups, dim=0)
        v_seq = v_seq.repeat_interleave(groups, dim=0)
        scale = softmax_scale if softmax_scale is not None else q.size(-1) ** -0.5
        scores = torch.matmul(q_seq.float(), k_seq.float().transpose(-2, -1))
        scores *= scale
        if alibi_slopes is not None:
            slopes = alibi_slopes if alibi_slopes.ndim == 1 else alibi_slopes[batch]
            query_positions = torch.arange(query_length, device=q.device).unsqueeze(1)
            key_positions = torch.arange(length, device=q.device).unsqueeze(0)
            distance = (query_positions + length - query_length - key_positions).abs()
            scores += -slopes[:, None, None] * distance
        mask = _attention_mask(
            query_length,
            length,
            causal,
            window_size,
            q.device,
        )
        if mask is not None:
            scores.masked_fill_(~mask.unsqueeze(0), -math.inf)
        softmax_lse = torch.logsumexp(scores, dim=-1)
        softmax_lses.append(
            torch.where(torch.isneginf(softmax_lse), math.inf, softmax_lse)
        )
        probabilities = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        outputs.append(torch.matmul(probabilities, v_seq.float()).to(q.dtype))

    return (
        torch.stack(outputs).transpose(1, 2),
        torch.stack(softmax_lses),
    )


def _attention_mask(q_len, k_len, causal, window_size, device):
    left, right = window_size
    if not causal and left < 0 and right < 0:
        return None

    query_positions = torch.arange(q_len, device=device).unsqueeze(1)
    key_positions = torch.arange(k_len, device=device).unsqueeze(0)
    aligned_query_positions = query_positions + k_len - q_len
    mask = torch.ones((q_len, k_len), dtype=torch.bool, device=device)
    if left >= 0:
        mask &= key_positions >= aligned_query_positions - left
    if causal:
        right = 0
    if right >= 0:
        mask &= key_positions <= aligned_query_positions + right
    return mask


@pytest.mark.parametrize(
    ("cache_seqlens", "dtype", "rtol", "atol"),
    (
        ((130, 300), torch.float16, 2e-2, 2e-2),
        ((130, 300), torch.bfloat16, 2e-2, 2e-2),
        # A length tensor must carry >= 2 entries: a single-entry tensor is
        # accepted by the `int64_t cache_seqlens` binding overload (scalar
        # metadata path), which the device-lengths provider rejects by design.
        ((130, 1), torch.float16, 2e-2, 2e-2),
    ),
)
def test_flash_attn_with_kvcache_mla_latent_decode(
    cache_seqlens,
    dtype,
    rtol,
    atol,
    device,
    implementation_index,
):
    """MLA latent decode through the index-1 provider: 4D unsqueezed
    q/out over a paged fused latent cache (K = first 576 columns, V =
    last 512, narrow views of one allocation) with a non-trivial block
    table spanning physical blocks."""
    if device != "cuda" or implementation_index != 1:
        pytest.skip("MLA latent decode is served by the NVIDIA index-1 provider")

    torch.manual_seed(13)
    batch_size, page_size = len(cache_seqlens), 256
    num_heads = 16
    k_dim, v_dim = 576, 512
    max_blocks = max((length + page_size - 1) // page_size for length in cache_seqlens)
    block_rows = []
    num_blocks = 0
    for length in cache_seqlens:
        blocks = (length + page_size - 1) // page_size
        row = list(range(num_blocks, num_blocks + blocks))
        row.extend([0] * (max_blocks - blocks))
        block_rows.append(row)
        num_blocks += blocks

    fused = torch.randn(
        (num_blocks, page_size, 1, k_dim + v_dim), dtype=dtype, device=device
    )
    k_cache = fused[:, :, :, :k_dim]
    v_cache = fused[:, :, :, k_dim:]
    block_table = torch.tensor(block_rows, dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor(cache_seqlens, dtype=torch.int32, device=device)
    q = torch.randn((batch_size, 1, num_heads, k_dim), dtype=dtype, device=device)
    out = torch.empty((batch_size, 1, num_heads, v_dim), dtype=dtype, device=device)

    infini.ops.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        None,
        None,
        None,
        None,
        cache_seqlens,
        None,
        None,
        block_table,
        None,
        None,
        True,
        (-1, -1),
        0.0,
        True,
        0,
        False,
        out,
        None,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    expected = _reference_flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        block_table=block_table,
        causal=True,
    )[0]
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)


def test_flash_attn_with_kvcache_mla_decode_requires_seqlens(
    device,
    implementation_index,
):
    """The MLA warp kernel reads per-sequence lengths unconditionally, so
    an absent `cache_seqlens` must be rejected by the provider rather
    than dereferenced (a None or scalar path would read a null device
    pointer)."""
    if device != "cuda" or implementation_index != 1:
        pytest.skip("MLA latent decode is served by the NVIDIA index-1 provider")

    fused = torch.randn((2, 256, 1, 1088), dtype=torch.float16, device=device)
    k_cache = fused[:, :, :, :576]
    v_cache = fused[:, :, :, 576:]
    block_table = torch.tensor(((0, 1), (0, 1)), dtype=torch.int32, device=device)
    q = torch.randn((2, 1, 16, 576), dtype=torch.float16, device=device)
    out = torch.empty((2, 1, 16, 512), dtype=torch.float16, device=device)

    with pytest.raises(ValueError, match="does not support these parameters"):
        infini.ops.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            block_table,
            None,
            None,
            True,
            (-1, -1),
            0.0,
            True,
            0,
            False,
            out,
            None,
            stream=get_stream(q.device),
            implementation_index=implementation_index,
        )
