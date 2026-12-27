#ifndef INFINI_OPS_ILUVATAR_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
#define INFINI_OPS_ILUVATAR_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_

#include <cassert>
#include <cmath>
#include <optional>
#include <type_traits>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/ops/flash_attn_with_kvcache/ordered_gqa.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/paged_attention_infinilm/kernel.h"

namespace infini::ops {
namespace flash_attn_with_kvcache_iluvatar_detail {

inline Tensor DecodeView(Tensor tensor) {
  return {tensor.data(),
          {tensor.size(0), tensor.size(2), tensor.size(3)},
          tensor.dtype(),
          tensor.device(),
          {tensor.stride(0), tensor.stride(2), tensor.stride(3)}};
}

inline Tensor LegacyCacheView(Tensor cache) {
  return {cache.data(),
          {cache.size(0), cache.size(2), cache.size(1), cache.size(3)},
          cache.dtype(),
          cache.device(),
          {cache.stride(0), cache.stride(2), cache.stride(1), cache.stride(3)}};
}

}  // namespace flash_attn_with_kvcache_iluvatar_detail

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kIluvatar>
    : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;
  using FlashAttnWithKvcache::operator();

  bool capture_safe() const override { return true; }

 private:
  bool use_split_decode() const {
    using namespace flash_attn_with_kvcache_iluvatar_detail;
    bool supported = q_shape_[2] == kHeads && k_cache_shape_[2] == kHeads;
#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
    supported |= q_shape_[2] == 4 && k_cache_shape_[2] == 1;
#endif
    return supported && q_dtype_ == DataType::kBFloat16 && q_shape_[0] == 1 &&
           q_shape_[1] == 1 && head_size_ == 128 && k_cache_shape_[1] == 256 &&
           has_block_table_ &&
           (block_table_shape_[1] >= 32 ||
            (q_shape_[2] == 4 && block_table_shape_[1] == 8)) &&
           block_table_shape_[1] <= 512 && !has_alibi_slopes_;
  }

 public:
  std::size_t workspace_size_in_bytes() const override {
    using namespace flash_attn_with_kvcache_iluvatar_detail;
    if (use_split_decode()) {
      if (q_shape_[2] == 4) {
        const int parts = block_table_shape_[1] == 8 ? 4 : 8;
        const int capacity = block_table_shape_[1] * 256;
        const int stride = capacity / (8 * parts) + 1;
        return (4 * (capacity + 8 * 130) + 4 * parts * stride * 132) *
               sizeof(float);
      }
      return kHeads * kSplits * sizeof(Partial);
    }
    return static_cast<std::size_t>(kMaxSplits) * q_shape_[0] * q_shape_[2] *
           (head_size_ + 2) * sizeof(float);
  }

  void operator()(const Tensor, Tensor, Tensor, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const int64_t,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<double>, const bool,
                  const std::vector<int64_t>, const double, const bool,
                  const int64_t, const bool, Tensor,
                  std::optional<Tensor>) const override {
    assert(false &&
           "Iluvatar native `FlashAttnWithKvcache` requires tensor "
           "`cache_seqlens`.");
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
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
                  const bool /*rotary_interleaved*/,
                  const int64_t /*num_splits*/, const bool return_softmax_lse,
                  Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    assert((head_size_ == 64 || head_size_ == 128) &&
           "Iluvatar native `FlashAttnWithKvcache` supports only head "
           "dimensions 64 and 128.");
    assert(q.size(1) == 1 && !k && !v && !rotary_cos && !rotary_sin &&
           cache_seqlens && !cache_batch_idx && !cache_leftpad && block_table &&
           causal && window_size == std::vector<int64_t>({-1, -1}) &&
           softcap == 0.0 && !return_softmax_lse && !softmax_lse &&
           (!alibi_slopes || alibi_slopes->ndim() == 1) &&
           "Iluvatar native `FlashAttnWithKvcache` supports only causal paged "
           "decode without KV update, rotary inputs, local windows, softcap, "
           "or auxiliary outputs.");

    const float scale = static_cast<float>(softmax_scale.value_or(
        1.0 / std::sqrt(static_cast<double>(head_size_))));

    using namespace flash_attn_with_kvcache_iluvatar_detail;
    // Q can be a slice of packed QKV. Singleton strides do not participate.
    if (use_split_decode() && workspace_ &&
        workspace_size_in_bytes_ >= workspace_size_in_bytes() &&
        block_table->size(1) == block_table_shape_[1] && q.stride(2) == 128 &&
        q.stride(3) == 1 && out.stride(2) == 128 && out.stride(3) == 1 &&
        k_cache.IsContiguous() && v_cache.IsContiguous() &&
        block_table->stride(1) == 1 &&
        block_table->dtype() == DataType::kInt32 &&
        cache_seqlens->dtype() == DataType::kInt32 &&
        (reinterpret_cast<uintptr_t>(q.data()) |
         reinterpret_cast<uintptr_t>(k_cache.data()) |
         reinterpret_cast<uintptr_t>(v_cache.data())) %
                alignof(__nv_bfloat162) ==
            0) {
      auto stream = static_cast<cudaStream_t>(stream_);
      auto* partial = static_cast<Partial*>(workspace_);
      auto* lengths = static_cast<const int*>(cache_seqlens->data());
      int capacity = block_table->size(1) * 256;
#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
      if (q_shape_[2] == 4) {
        auto* table = static_cast<const int*>(block_table->data());
        auto* acc = static_cast<float*>(workspace_);
        float* peak = acc + 32 * 128;
        float* sums = peak + 32;
        float* scores = sums + 32;
        GqaScores<<<512, 256, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(q.data()),
            static_cast<const __nv_bfloat162*>(k_cache.data()), table, lengths,
            capacity, scale, scores);
        float* tiles = scores + 4 * capacity;
        // Match the generic backend's split count and page boundaries.
        auto launch = [&](auto splits) {
          constexpr int parts = decltype(splits)::value;
          const int stride = capacity / (8 * parts) + 1;
          GqaTiles<parts>
              <<<dim3((stride + kGroup - 1) / kGroup, 4 * parts / kTileHeads),
                 kGroup * 32, 0, stream>>>(
                  scores, static_cast<const __nv_bfloat162*>(v_cache.data()),
                  table, lengths, capacity, stride, tiles);
          GqaFold<parts><<<4 * parts, 160, 0, stream>>>(
              tiles, lengths, capacity, stride, acc, peak, sums);
          GqaCombine<parts><<<4, 128, 0, stream>>>(
              acc, peak, sums, static_cast<__nv_bfloat16*>(out.data()));
        };
        if (block_table_shape_[1] == 8)
          launch(std::integral_constant<int, 4>{});
        else
          launch(std::integral_constant<int, 8>{});
        return;
      }
#endif
      Split<<<dim3(kHeads, kSplits / 2), 64, 0, stream>>>(
          static_cast<const __nv_bfloat162*>(q.data()),
          static_cast<const __nv_bfloat162*>(k_cache.data()),
          static_cast<const __nv_bfloat162*>(v_cache.data()),
          static_cast<const int*>(block_table->data()), lengths, capacity,
          scale, partial);
      Combine<<<kHeads, 128, 0, stream>>>(
          partial, lengths, capacity, static_cast<__nv_bfloat16*>(out.data()));
      return;
    }

    auto q_view = flash_attn_with_kvcache_iluvatar_detail::DecodeView(q);
    auto out_view = flash_attn_with_kvcache_iluvatar_detail::DecodeView(out);
    auto legacy_k_cache =
        flash_attn_with_kvcache_iluvatar_detail::LegacyCacheView(k_cache);
    auto legacy_v_cache =
        flash_attn_with_kvcache_iluvatar_detail::LegacyCacheView(v_cache);
    CudaPagedAttentionInfinilm<Runtime<Device::Type::kIluvatar>> provider{
        q_view,         legacy_k_cache, legacy_v_cache, *block_table,
        *cache_seqlens, alibi_slopes,   scale,          out_view};
    provider.set_stream(stream_);
    provider.set_workspace(workspace_);
    provider.set_workspace_size_in_bytes(workspace_size_in_bytes_);
    provider(q_view, legacy_k_cache, legacy_v_cache, *block_table,
             *cache_seqlens, alibi_slopes, scale, out_view);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
