#include "linked/torch/kunlun/ops/flash_attn_with_kvcache/xpu_flash_attn.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "linked/torch/kunlun/cache_layout.h"
#include "native/kunlun/elementwise_common.h"
#include "native/kunlun/launch2_declarations.h"
#include "native/kunlun/scratch_cache.h"

// Vendor `libxpu_flash_attention.so` (xmlir package) provides the bf16 paged
// decode entry `paged_attention_xft`. Its declaration lives in
// torch_xmlir/xhpc/xfa/include/flash_api.h (not on the CMake include path);
// the signature below mirrors that header and the linked required symbol.
#include <xpu/refactor/context/newcontext.h>
#include <xpu/refactor/core/dtype.h>
#include <xpu/xdnn_types.h>

namespace baidu::xpu::xfa {

template <typename T, typename TKVCACHE, typename TO, typename TL,
          typename TGEMM0, typename TGEMM1, typename TEW, typename TID,
          bool v_transed, int quant_mode>
int paged_attention_xft(
    api::Context* ctx, TO* out, const T* query, const T* key, const T* value,
    const TKVCACHE* key_cache, const TKVCACHE* value_cache,
    std::int64_t num_kv_heads, float scale, const TID* block_table,
    const api::VectorParam<TID>& context_len,
    const api::VectorParam<TID>& valid_batch, std::int64_t block_size,
    std::int64_t max_context_len, const float* alibi_slopes,
    std::int64_t batch_num, std::int64_t head_num, std::int64_t head_dim,
    std::int64_t max_num_blocks_per_seq = -1, const TO* shift = nullptr,
    const TO* smooth = nullptr, const float* query_maxptr = nullptr,
    const float* key_cache_maxptr = nullptr,
    const float* value_cache_maxptr = nullptr,
    const T* key_cache_scales = nullptr, const T* key_cache_zeros = nullptr,
    const T* value_cache_scales = nullptr, const T* value_cache_zeros = nullptr,
    float* out_maxptr = nullptr, std::int64_t v_head_dim = -1,
    const float* attn_sink = nullptr, std::int64_t max_window_size = -1,
    std::int64_t total_kv_block_num = -1,
    const float* nonlinear_distances = nullptr, float* lse = nullptr);

}  // namespace baidu::xpu::xfa

namespace infini::ops {

namespace {

struct VendorPagedAttnXft {
  static int call_bf16(baidu::xpu::api::Context* ctx, bfloat16* out,
                       const bfloat16* query, const bfloat16* key_cache,
                       const bfloat16* value_cache, std::int64_t num_kv_heads,
                       float scale, const int* block_table,
                       const int* context_len_dev,
                       const std::vector<int>& context_len_host,
                       std::int64_t block_size, std::int64_t max_context_len,
                       std::int64_t batch, std::int64_t head_num,
                       std::int64_t head_dim, std::int64_t max_blocks) {
    baidu::xpu::api::VectorParam<int> ctxlen{
        const_cast<int*>(context_len_host.data()),
        static_cast<int>(context_len_host.size()),
        const_cast<int*>(context_len_dev)};
    baidu::xpu::api::VectorParam<int> valid_batch{nullptr, 0, nullptr};
    return baidu::xpu::xfa::paged_attention_xft<bfloat16, bfloat16, bfloat16,
                                                float, tfloat32, tfloat32,
                                                float, int, false, 0>(
        ctx, out, query, /*key=*/nullptr, /*value=*/nullptr, key_cache,
        value_cache, num_kv_heads, scale, block_table, ctxlen, valid_batch,
        block_size, max_context_len,
        /*alibi_slopes=*/nullptr, batch, head_num, head_dim, max_blocks);
  }
};

baidu::xpu::api::Context* DecodeVendorContext(void* stream) {
  thread_local baidu::xpu::api::Context* ctx = nullptr;
  if (ctx == nullptr) {
    ctx = baidu::xpu::api::create_context();
  }
  ctx->set_stream(static_cast<XPUStream>(stream));
  return ctx;
}

template <typename T>
int KvcacheRun(void* stream, const Tensor& q, const Tensor& k_cache,
               const Tensor& v_cache, const Tensor& cache_seqlens,
               const Tensor& block_table, const Tensor& out, int64_t batch,
               int64_t head_num, int64_t kv_head_num, int64_t head_dim,
               int64_t block_size, float scale, int dtype_tag) {
  assert(q.size(1) == 1 && q.stride(3) == 1 &&
         "kunlun FlashAttnWithKvcache requires [batch, 1, heads, dim] Q");
  assert(kunlun_layout::HeadMajorDenseCache(k_cache) &&
         kunlun_layout::HeadMajorDenseCache(v_cache) &&
         "kunlun FlashAttnWithKvcache requires dense head-major caches");

  // Compact split fused-QKV views to dense [batch, heads, dim]. The vendor
  // advances between batches by heads * dim.
  const T* query = static_cast<const T*>(q.data());
  const bool q_dense = q.stride(0) == q.size(2) * q.size(3) &&
                       q.stride(2) == static_cast<int64_t>(q.size(3));
  if (!q_dense) {
    const int64_t q_elems = batch * head_num * head_dim;
    void* q_dense_raw =
        kunlun_scratch::Acquire(stream, q_elems * sizeof(T), "xfa_qdense");
    if (q_dense_raw == nullptr) {
      return -1002;
    }
    T* q_dense = static_cast<T*>(q_dense_raw);
    const long long shape[3] = {batch, head_num, head_dim};
    const long long in_strides[3] = {static_cast<long long>(q.stride(0)),
                                     static_cast<long long>(q.stride(2)), 1};
    const long long out_strides[3] = {head_num * head_dim, head_dim, 1};
    kunlun_launch::LaunchCopy(sizeof(T), q_dense, q.data(), 3, shape,
                              in_strides, out_strides, q_elems, stream);
    query = q_dense;
  }

  // The vendor reads host lengths for launch planning and device lengths in
  // the kernel, so materialize the per-sequence lengths once per call.
  assert(cache_seqlens.ndim() == 1 &&
         cache_seqlens.size(0) == static_cast<size_t>(batch) &&
         "kunlun FlashAttnWithKvcache requires one cache length per batch");
  thread_local std::vector<int> context_len_host;
  context_len_host.assign(static_cast<size_t>(batch), 0);
  const int* context_len_dev = static_cast<const int*>(cache_seqlens.data());
  xpu_wait(nullptr);
  if (xpu_memcpy(context_len_host.data(), context_len_dev,
                 context_len_host.size() * sizeof(int),
                 XPU_DEVICE_TO_HOST) != 0) {
    return -1000;
  }

  const int64_t max_context_len = block_table.size(1) * block_size;
  const int64_t max_blocks_per_seq = block_table.size(1);
  const int* block_table_ptr = static_cast<const int*>(block_table.data());
  const int num_blocks = static_cast<int>(k_cache.size(0));
  const auto* key_cache = static_cast<const T*>(k_cache.data());
  const auto* value_cache = static_cast<const T*>(v_cache.data());
  auto* out_ptr = static_cast<T*>(const_cast<void*>(out.data()));

  int max_len = 0;
  for (int64_t b = 0; b < batch; ++b) {
    const int clen = context_len_host[b];
    if (clen < 0 || clen > static_cast<int>(max_context_len)) {
      return -1004;
    }
    max_len = std::max(max_len, clen);
  }

  // Decode fast path: bf16 uses the vendor xft entry directly on the raw
  // head-major cache. fp16 intentionally uses the decomposed chain because
  // the vendor library does not instantiate xft for float16.
  if (max_len > 0) {
    const int64_t pages = (max_len + block_size - 1) / block_size;
    const int64_t vendor_max_context_len = pages * block_size;
    if constexpr (std::is_same<T, bfloat16>::value) {
      baidu::xpu::api::Context* ctx = DecodeVendorContext(stream);
      const int rc = VendorPagedAttnXft::call_bf16(
          ctx, static_cast<bfloat16*>(out_ptr),
          static_cast<const bfloat16*>(query),
          static_cast<const bfloat16*>(key_cache),
          static_cast<const bfloat16*>(value_cache),
          static_cast<std::int64_t>(kv_head_num), scale, block_table_ptr,
          context_len_dev, context_len_host,
          static_cast<std::int64_t>(block_size), vendor_max_context_len,
          static_cast<std::int64_t>(batch), static_cast<std::int64_t>(head_num),
          static_cast<std::int64_t>(head_dim),
          static_cast<std::int64_t>(max_blocks_per_seq));
      if (rc == 0) {
        return 0;
      }
      // Warn once so a persistent vendor failure is visible without spamming
      // stderr on every layer/token when the fallback remains active.
      static std::atomic<bool> xft_warned{false};
      if (!xft_warned.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "InfiniOps Kunlun: paged_attention_xft failed with rc=%d; "
                     "falling back to decomposed decode attention\n",
                     rc);
      }
    }
  }

  // Fallback decomposed chain: gather the paged cache, broadcast KV heads to
  // query heads, then run QK -> softmax -> Pv with local kernels.
  int clen_eff = max_len;
  if (clen_eff <= 0 || clen_eff > static_cast<int>(max_context_len)) {
    clen_eff = static_cast<int>(max_context_len);
  }
  const int clen_max = clen_eff;
  const int64_t kv_gather_elems = batch * clen_max * head_num * head_dim;
  const size_t dec_bytes =
      static_cast<size_t>(kv_gather_elems) * 4 * sizeof(T) +
      static_cast<size_t>(batch) * head_num * clen_max * sizeof(float);
  void* dec_scratch = kunlun_scratch::Acquire(stream, dec_bytes, "xfa_dec");
  if (dec_scratch == nullptr) {
    return -1002;
  }
  auto* k_tmp = static_cast<T*>(dec_scratch);
  auto* v_tmp = k_tmp + kv_gather_elems;
  auto* k_ext = v_tmp + kv_gather_elems;
  auto* v_ext = k_ext + kv_gather_elems;
  float* scores = reinterpret_cast<float*>(v_ext + kv_gather_elems);

  for (int64_t b = 0; b < batch; ++b) {
    const int clen = context_len_host[b];
    const int* block_table_row = block_table_ptr + b * max_blocks_per_seq;
    T* k_b = k_ext + b * clen_max * head_num * head_dim;
    T* v_b = v_ext + b * clen_max * head_num * head_dim;
    T* out_b = out_ptr + b * head_num * head_dim;
    kunlun_launch::LaunchGatherPage(
        k_tmp, key_cache, block_table_row, static_cast<int>(max_blocks_per_seq),
        static_cast<int>(block_size), static_cast<int>(kv_head_num),
        static_cast<int>(head_dim), clen, num_blocks, dtype_tag, stream);
    kunlun_launch::LaunchGatherPage(
        v_tmp, value_cache, block_table_row,
        static_cast<int>(max_blocks_per_seq), static_cast<int>(block_size),
        static_cast<int>(kv_head_num), static_cast<int>(head_dim), clen,
        num_blocks, dtype_tag, stream);
    kunlun_launch::LaunchGqaBroadcast(
        k_b, k_tmp, clen, static_cast<int>(kv_head_num),
        static_cast<int>(head_num), static_cast<int>(head_dim), stream);
    kunlun_launch::LaunchGqaBroadcast(
        v_b, v_tmp, clen, static_cast<int>(kv_head_num),
        static_cast<int>(head_num), static_cast<int>(head_dim), stream);

    const T* q_b = query + b * head_num * head_dim;
    kunlun_launch::LaunchQK(scores + b * head_num * clen_max, q_b, k_b, scale,
                            clen, static_cast<int>(head_num),
                            static_cast<int>(head_dim), dtype_tag, stream);
    kunlun_launch::LaunchPv(out_b, scores + b * head_num * clen_max, v_b, clen,
                            static_cast<int>(head_num),
                            static_cast<int>(head_dim), dtype_tag, stream);
  }
  xpu_wait(static_cast<XPUStream>(stream));
  return 0;
}

}  // namespace

bool Operator<FlashAttnWithKvcache, Device::Type::kKunlun, 16>::supports_impl(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin,
    const std::optional<Tensor> cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) {
  if (k || v || rotary_cos || rotary_sin || cache_batch_idx || cache_leftpad ||
      alibi_slopes || window_size != std::vector<int64_t>{-1, -1} ||
      softcap != 0.0 || num_splits != 0 || return_softmax_lse || softmax_lse ||
      !cache_seqlens) {
    return false;
  }
  if (!FlashAttnWithKvcache::supports(
          q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
          cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
          softmax_scale, causal, window_size, softcap, rotary_interleaved,
          num_splits, return_softmax_lse, out, softmax_lse)) {
    return false;
  }
  const int64_t page_size = static_cast<int64_t>(k_cache.size(1));
  // The vendor kernel writes packed [batch, 1, heads, dim] rows from
  // out.data(), addressing batch b at b * heads * dim; dense batch and head
  // strides are required so a strided output view is not silently misplaced.
  // The query sequence length is fixed at 1 (checked below), so stride(1) is
  // irrelevant.
  const bool out_dense =
      out.stride(0) ==
          static_cast<int64_t>(out.size(1) * out.size(2) * out.size(3)) &&
      out.stride(2) == static_cast<int64_t>(out.size(3));
  return block_table.has_value() && block_table->size(1) > 0 &&
         kunlun_layout::HeadMajorDenseCache(k_cache) &&
         kunlun_layout::HeadMajorDenseCache(v_cache) && out_dense &&
         q.size(1) == 1 && page_size > 0 && page_size <= 512 &&
         k_cache.size(3) == q.size(3) && v_cache.size(3) == q.size(3) &&
         q.size(3) % 4 == 0 && kunlun_layout::WordAligned(q) &&
         kunlun_layout::WordAligned(k_cache) &&
         kunlun_layout::WordAligned(v_cache) &&
         kunlun_layout::WordAligned(out) &&
         (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat16);
}

bool Operator<FlashAttnWithKvcache, Device::Type::kKunlun, 16>::supports(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin,
    const std::optional<Tensor> cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) {
  return supports_impl(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                       cache_seqlens, cache_batch_idx, cache_leftpad,
                       block_table, alibi_slopes, softmax_scale, causal,
                       window_size, softcap, rotary_interleaved, num_splits,
                       return_softmax_lse, out, softmax_lse);
}

bool Operator<FlashAttnWithKvcache, Device::Type::kKunlun, 16>::supports(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin, const int64_t cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) {
  (void)cache_seqlens;
  return supports(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                  std::optional<Tensor>{}, cache_batch_idx, cache_leftpad,
                  block_table, alibi_slopes, softmax_scale, causal, window_size,
                  softcap, rotary_interleaved, num_splits, return_softmax_lse,
                  out, softmax_lse);
}

void Operator<FlashAttnWithKvcache, Device::Type::kKunlun, 16>::operator()(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin, const int64_t cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) const {
  (void)causal;
  (void)rotary_interleaved;
  assert(false &&
         "kunlun flash_attn_with_kvcache requires tensor cache_seqlens; the "
         "scalar overload is not supported");
}

void Operator<FlashAttnWithKvcache, Device::Type::kKunlun, 16>::operator()(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin,
    const std::optional<Tensor> cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) const {
  (void)causal;
  (void)rotary_interleaved;
  assert((!k && !v && !rotary_cos && !rotary_sin && !cache_batch_idx &&
          !cache_leftpad && !alibi_slopes &&
          window_size == std::vector<int64_t>{-1, -1} && softcap == 0.0 &&
          num_splits == 0 && !return_softmax_lse && !softmax_lse) &&
         "kunlun FlashAttnWithKvcache received an unsupported option");
  assert(cache_seqlens && block_table &&
         "kunlun FlashAttnWithKvcache requires paged KV and cache lengths");
  assert(q.size(1) == 1 &&
         "kunlun FlashAttnWithKvcache supports one query token per batch");
  assert(
      (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat16) &&
      "kunlun FlashAttnWithKvcache requires 16-bit query dtype");
  assert(kunlun_layout::HeadMajorDenseCache(k_cache) &&
         kunlun_layout::HeadMajorDenseCache(v_cache) &&
         "kunlun FlashAttnWithKvcache requires dense head-major caches");
  assert(out.stride(0) ==
             static_cast<int64_t>(out.size(1) * out.size(2) * out.size(3)) &&
         out.stride(2) == static_cast<int64_t>(out.size(3)) &&
         "kunlun FlashAttnWithKvcache requires a dense output");
  assert(kunlun_layout::WordAligned(q) && kunlun_layout::WordAligned(k_cache) &&
         kunlun_layout::WordAligned(v_cache) &&
         kunlun_layout::WordAligned(out) &&
         "kunlun FlashAttnWithKvcache requires 8-byte aligned pointers");

  const int64_t batch = q.size(0);
  const int64_t head_num = q.size(2);
  const int64_t head_dim = q.size(3);
  const int64_t kv_head_num = k_cache.size(2);
  const int64_t block_size = k_cache.size(1);
  const float scale = static_cast<float>(
      softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));
  const int dtype_tag = detail::KunlunDtypeTag(q.dtype());

  int rc;
  if (q.dtype() == DataType::kBFloat16) {
    rc = KvcacheRun<bfloat16>(stream_, q, k_cache, v_cache, *cache_seqlens,
                              *block_table, out, batch, head_num, kv_head_num,
                              head_dim, block_size, scale, dtype_tag);
  } else {
    rc = KvcacheRun<float16>(stream_, q, k_cache, v_cache, *cache_seqlens,
                             *block_table, out, batch, head_num, kv_head_num,
                             head_dim, block_size, scale, dtype_tag);
  }
  if (rc != 0) {
    throw std::runtime_error("kunlun paged_attention_xft failed, rc=" +
                             std::to_string(rc));
  }
}

}  // namespace infini::ops
