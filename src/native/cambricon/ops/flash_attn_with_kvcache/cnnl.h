#ifndef INFINI_OPS_CAMBRICON_FLASH_ATTN_WITH_KVCACHE_CNNL_H_
#define INFINI_OPS_CAMBRICON_FLASH_ATTN_WITH_KVCACHE_CNNL_H_

#include <cnnl_extra.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "native/cambricon/cnnl_utils.h"
#include "native/cambricon/cnrt_utils.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconTransposeCacheLaunch(
    cnrtQueue_t queue, const void* src, void* dst, size_t batch,
    size_t cache_len, size_t heads, size_t head_dim, int64_t batch_stride,
    int64_t cache_stride, int64_t head_stride, const int32_t* lengths,
    const int32_t* block_table, size_t max_blocks,
    size_t destination_block_size, int32_t* destination_block_table,
    size_t element_size);

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kCambricon>
    : public FlashAttnWithKvcache {
 public:
  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const std::optional<Tensor> cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    if (q.device().type() != Device::Type::kCambricon ||
        q.device().index() < 0 || q.ndim() != 4 || q.size(1) != 1 ||
        (q.dtype() != DataType::kFloat16 && q.dtype() != DataType::kBFloat16) ||
        k_cache.shape() != v_cache.shape() || k_cache.ndim() != 4 ||
        k_cache.dtype() != q.dtype() || v_cache.dtype() != q.dtype() ||
        out.dtype() != q.dtype() || out.shape() != q.shape() ||
        q.size(2) == 0 || k_cache.size(2) == 0 ||
        q.size(2) % k_cache.size(2) != 0 || q.size(3) != k_cache.size(3) ||
        k_cache.size(3) < 16 || k_cache.size(3) > 576 || q.stride(-1) != 1 ||
        k_cache.stride(-1) != 1 || v_cache.stride(-1) != 1 ||
        out.stride(-1) != 1 || !q.data() || !k_cache.data() ||
        !v_cache.data() || !out.data()) {
      return false;
    }

    const auto same_device = [&](const Tensor& tensor) {
      return tensor.device() == q.device();
    };
    if (!same_device(k_cache) || !same_device(v_cache) || !same_device(out) ||
        !cache_seqlens || !same_device(*cache_seqlens) || !block_table ||
        !same_device(*block_table)) {
      return false;
    }
    if (cache_seqlens->dtype() != DataType::kInt32 ||
        cache_seqlens->ndim() != 1 || cache_seqlens->size(0) != q.size(0) ||
        !cache_seqlens->IsContiguous() || !cache_seqlens->data() ||
        block_table->dtype() != DataType::kInt32 || block_table->ndim() != 2 ||
        block_table->size(0) != q.size(0) || block_table->size(1) == 0 ||
        !block_table->IsContiguous() || !block_table->data()) {
      return false;
    }

    return !k && !v && !rotary_cos && !rotary_sin && !cache_batch_idx &&
           !cache_leftpad && !alibi_slopes && softmax_scale.has_value() &&
           causal && window_size == std::vector<int64_t>({-1, -1}) &&
           softcap == 0.0 && num_splits == 0 && !return_softmax_lse &&
           !softmax_lse;
  }

  Operator(const Tensor q, Tensor k_cache, Tensor v_cache,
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
           std::optional<Tensor> softmax_lse)
      : Operator(q, k_cache, v_cache, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, std::optional<Tensor>{}, cache_batch_idx,
                 cache_leftpad, block_table, alibi_slopes, softmax_scale,
                 causal, window_size, softcap, rotary_interleaved, num_splits,
                 return_softmax_lse, out, softmax_lse) {
    assert(cache_seqlens >= 0 &&
           "Cambricon FlashAttnWithKvcache requires non-negative lengths");
  }

  Operator(const Tensor q, Tensor k_cache, Tensor v_cache,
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
           std::optional<Tensor> softmax_lse)
      : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse) {
    Initialize(q, k_cache, v_cache, out, *block_table);
  }

  using FlashAttnWithKvcache::operator();

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const int64_t cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    (*this)(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
            std::optional<Tensor>{}, cache_batch_idx, cache_leftpad,
            block_table, alibi_slopes, softmax_scale, causal, window_size,
            softcap, rotary_interleaved, num_splits, return_softmax_lse, out,
            softmax_lse);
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
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    if (!supports(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                  cache_seqlens, cache_batch_idx, cache_leftpad, block_table,
                  alibi_slopes, softmax_scale, causal, window_size, softcap,
                  rotary_interleaved, num_splits, return_softmax_lse, out,
                  softmax_lse)) {
      throw std::invalid_argument(
          "Cambricon FlashAttnWithKvcache metadata changed after Make");
    }

    auto* workspace =
        static_cast<char*>(workspace_ ? workspace_ : default_workspace_.get());
    const auto available =
        workspace_ ? workspace_size_in_bytes_ : workspace_size_;
    assert(available >= workspace_size_ &&
           "Cambricon FlashAttnWithKvcache workspace is too small");
    auto* key = workspace + key_offset_;
    auto* value = workspace + value_offset_;
    auto* attention_workspace = workspace + attention_offset_;
    auto* destination_block_table =
        reinterpret_cast<int32_t*>(workspace + destination_block_table_offset_);

    INFINI_OPS_CNNL_CHECK(cnnlSetQueue(
        cnnl_handle_.get(), static_cast<cnrtQueue_t>(stream_ ? stream_ : 0)));
    CambriconTransposeCacheLaunch(
        static_cast<cnrtQueue_t>(stream_ ? stream_ : 0), k_cache.data(), key,
        q.size(0), k_cache.size(1), k_cache.size(2), k_cache.size(3),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        static_cast<const int32_t*>(cache_seqlens->data()),
        static_cast<const int32_t*>(block_table->data()), block_table->size(1),
        destination_block_size_, destination_block_table,
        k_cache.element_size());
    CambriconTransposeCacheLaunch(
        static_cast<cnrtQueue_t>(stream_ ? stream_ : 0), v_cache.data(), value,
        q.size(0), v_cache.size(1), v_cache.size(2), v_cache.size(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        static_cast<const int32_t*>(cache_seqlens->data()),
        static_cast<const int32_t*>(block_table->data()), block_table->size(1),
        destination_block_size_, destination_block_table,
        v_cache.element_size());
    INFINI_OPS_CNNL_CHECK(cnnlSingleQueryCachedKVAttn_v3(
        cnnl_handle_.get(), nullptr, query_desc_.get(), q.data(),
        key_contiguous_desc_.get(), key, value_contiguous_desc_.get(), value,
        nullptr, nullptr, nullptr, nullptr, lengths_desc_.get(),
        cache_seqlens->data(), block_table_desc_.get(), destination_block_table,
        nullptr, nullptr, CNNL_QUANTIZE_NONE,
        static_cast<int>(block_table->size(1) * k_cache.size(1)),
        std::numeric_limits<int>::max(), -1, static_cast<float>(*softmax_scale),
        false, attention_workspace, attention_workspace_size_, out_desc_.get(),
        out.data(), nullptr, nullptr));
    CNRT_CHECK(cnrtGetLastError());
  }

  bool capture_safe() const override { return true; }

  std::size_t workspace_size_in_bytes() const override {
    return workspace_size_;
  }

 private:
  static std::size_t AlignUp(std::size_t value) {
    return (value + 127) / 128 * 128;
  }

  static Tensor::Strides ContiguousStrides(const Tensor::Shape& shape) {
    Tensor::Strides strides(shape.size());
    Tensor::Stride stride{1};
    for (std::size_t i = shape.size(); i-- > 0;) {
      strides[i] = stride;
      stride *= static_cast<Tensor::Stride>(shape[i]);
    }
    return strides;
  }

  void Initialize(const Tensor q, const Tensor k_cache, const Tensor v_cache,
                  const Tensor out, const Tensor& block_table) {
    const Tensor::Shape q_shape{q.shape()};
    const Tensor::Shape out_shape{out.shape()};
    const Tensor::Strides q_strides{q.strides()};
    const Tensor::Strides out_strides{out.strides()};
    const Tensor::Shape cache_shape{k_cache.shape()};
    constexpr std::size_t destination_block_size = 64;
    const auto source_context = block_table.size(1) * k_cache.size(1);
    const auto blocks_per_sequence =
        (source_context + destination_block_size - 1) / destination_block_size;
    const auto destination_blocks = q.size(0) * blocks_per_sequence;
    const Tensor::Shape destination_cache_shape{
        destination_blocks, k_cache.size(2), destination_block_size,
        k_cache.size(3)};
    cnnl_handle_ = cnnl_utils::CreateHandle();
    query_desc_ =
        cnnl_utils::MakeTensorDescriptor(q.dtype(), q_shape, q_strides);
    out_desc_ =
        cnnl_utils::MakeTensorDescriptor(out.dtype(), out_shape, out_strides);
    const auto destination_strides = ContiguousStrides(destination_cache_shape);
    key_contiguous_desc_ = cnnl_utils::MakeTensorDescriptor(
        k_cache.dtype(), destination_cache_shape, destination_strides);
    value_contiguous_desc_ = cnnl_utils::MakeTensorDescriptor(
        v_cache.dtype(), destination_cache_shape, destination_strides);
    lengths_desc_ = cnnl_utils::MakeTensorDescriptor(
        DataType::kInt32, Tensor::Shape{q.size(0)}, Tensor::Strides{1});
    block_table_desc_ = cnnl_utils::MakeTensorDescriptor(
        DataType::kInt32, Tensor::Shape{q.size(0), blocks_per_sequence},
        Tensor::Strides{static_cast<Tensor::Stride>(blocks_per_sequence), 1});

    const auto max_context_len = static_cast<int>(source_context);
    INFINI_OPS_CNNL_CHECK(cnnlGetSingleQueryCachedKVAttnWorkspaceSize_v2(
        cnnl_handle_.get(), nullptr, query_desc_.get(),
        key_contiguous_desc_.get(), value_contiguous_desc_.get(),
        max_context_len, &attention_workspace_size_));

    const auto key_bytes =
        AlignUp(destination_blocks * k_cache.size(2) * destination_block_size *
                k_cache.size(3) * k_cache.element_size());
    const auto value_bytes = key_bytes;
    key_offset_ = 0;
    value_offset_ = key_bytes;
    attention_offset_ = value_offset_ + value_bytes;
    workspace_size_ = attention_offset_ + AlignUp(attention_workspace_size_);
    destination_block_table_offset_ = workspace_size_;
    workspace_size_ +=
        AlignUp(q.size(0) * blocks_per_sequence * sizeof(int32_t));
    default_workspace_ = cnrt_utils::AllocateDeviceBuffer(workspace_size_);
  }

  cnnl_utils::Handle cnnl_handle_{};
  cnnl_utils::TensorDescriptor query_desc_{};
  cnnl_utils::TensorDescriptor out_desc_{};
  cnnl_utils::TensorDescriptor key_contiguous_desc_{};
  cnnl_utils::TensorDescriptor value_contiguous_desc_{};
  cnnl_utils::TensorDescriptor lengths_desc_{};
  cnnl_utils::TensorDescriptor block_table_desc_{};
  cnrt_utils::DeviceBuffer default_workspace_{};
  std::size_t key_offset_{0};
  std::size_t value_offset_{0};
  std::size_t attention_offset_{0};
  std::size_t destination_block_table_offset_{0};
  std::size_t workspace_size_{0};
  std::size_t attention_workspace_size_{0};
  static constexpr std::size_t destination_block_size_{64};
};

}  // namespace infini::ops

#endif
