#ifndef INFINI_OPS_CAMBRICON_FLASH_ATTN_VARLEN_FUNC_CNNL_H_
#define INFINI_OPS_CAMBRICON_FLASH_ATTN_VARLEN_FUNC_CNNL_H_

#include <cnnl_extra.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "native/cambricon/cnnl_utils.h"
#include "native/cambricon/cnrt_utils.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconGatherPagedCacheLaunch(
    cnrtQueue_t queue, const void* src, void* dst, size_t batch,
    size_t page_size, size_t heads, size_t head_dim, int64_t block_stride,
    int64_t page_stride, int64_t head_stride, const int32_t* cumulative_lengths,
    const int32_t* block_table, size_t max_blocks, size_t element_size);

namespace cambricon_varlen_detail {
struct FlashAttentionDescriptorDeleter {
  using pointer = cnnlFlashAttentionDescriptor_t;

  void operator()(pointer descriptor) const noexcept {
    if (descriptor) {
      (void)cnnlDestroyFlashAttentionDescriptor(descriptor);
    }
  }
};

using FlashAttentionDescriptor =
    std::unique_ptr<std::remove_pointer_t<cnnlFlashAttentionDescriptor_t>,
                    FlashAttentionDescriptorDeleter>;
}  // namespace cambricon_varlen_detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kCambricon>
    : public FlashAttnVarlenFunc {
 public:
  static bool supports(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t>& window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, const Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    if (q.device().type() != Device::Type::kCambricon ||
        q.device().index() < 0 || q.ndim() != 3 || k.ndim() != 4 ||
        v.ndim() != 4 || k.shape() != v.shape() ||
        (q.dtype() != DataType::kFloat16 && q.dtype() != DataType::kBFloat16) ||
        k.dtype() != q.dtype() || v.dtype() != q.dtype() ||
        out.dtype() != q.dtype() || out.shape() != q.shape() ||
        q.size(1) == 0 || k.size(2) == 0 || q.size(1) % k.size(2) != 0 ||
        q.size(2) != k.size(3) || q.size(2) > 512 || q.stride(-1) != 1 ||
        k.stride(-1) != 1 || v.stride(-1) != 1 || out.stride(-1) != 1 ||
        !q.data() || !k.data() || !v.data() || !out.data()) {
      return false;
    }
    if (cu_seqlens_q.dtype() != DataType::kInt32 ||
        cu_seqlens_k.dtype() != DataType::kInt32 ||
        cu_seqlens_q.shape() != cu_seqlens_k.shape() ||
        cu_seqlens_q.size(0) < 2 || !cu_seqlens_q.IsContiguous() ||
        !cu_seqlens_k.IsContiguous() || !cu_seqlens_q.data() ||
        !cu_seqlens_k.data()) {
      return false;
    }
    if (!block_table || block_table->dtype() != DataType::kInt32 ||
        block_table->ndim() != 2 ||
        block_table->size(0) != cu_seqlens_q.size(0) - 1 ||
        block_table->size(1) == 0 || !block_table->IsContiguous() ||
        !block_table->data()) {
      return false;
    }

    const auto scale =
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(q.size(2))));
    return !alibi_slopes && cu_seqlens_q.device() == q.device() &&
           cu_seqlens_k.device() == q.device() &&
           block_table->device() == q.device() && max_seqlen_q > 0 &&
           max_seqlen_k > 0 &&
           max_seqlen_q <= std::numeric_limits<int>::max() &&
           max_seqlen_k <= std::numeric_limits<int>::max() &&
           dropout_p == 0.0 && softmax_scale.has_value() && scale > 0.0 &&
           scale <= 1.0 && causal &&
           window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
           !deterministic && !return_attn_probs && !softmax_lse && !s_dmask;
  }

  Operator(const Tensor q, const Tensor k, const Tensor v,
           const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
           const std::optional<Tensor> alibi_slopes,
           const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
           const int64_t max_seqlen_k, const double dropout_p,
           const std::optional<double> softmax_scale, const bool causal,
           const std::vector<int64_t>& window_size, const double softcap,
           const bool deterministic, const bool return_attn_probs,
           const Tensor out, std::optional<Tensor> softmax_lse,
           std::optional<Tensor> s_dmask)
      : FlashAttnVarlenFunc(q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes,
                            block_table, max_seqlen_q, max_seqlen_k, dropout_p,
                            softmax_scale, causal, window_size, softcap,
                            deterministic, return_attn_probs, out, softmax_lse,
                            s_dmask) {
    Initialize(q, k, cu_seqlens_q, *block_table, out, max_seqlen_q,
               max_seqlen_k, softmax_scale);
  }

  using FlashAttnVarlenFunc::operator();

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<Tensor> block_table,
                  const int64_t max_seqlen_q, const int64_t max_seqlen_k,
                  const double dropout_p,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool deterministic, const bool return_attn_probs,
                  const Tensor out, std::optional<Tensor> softmax_lse,
                  std::optional<Tensor> s_dmask) const override {
    if (!supports(q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes,
                  block_table, max_seqlen_q, max_seqlen_k, dropout_p,
                  softmax_scale, causal, window_size, softcap, deterministic,
                  return_attn_probs, out, softmax_lse, s_dmask)) {
      throw std::invalid_argument(
          "Cambricon FlashAttnVarlenFunc metadata changed after Make");
    }

    if (!workspace_ && !default_workspace_) {
      default_workspace_ = cnrt_utils::AllocateDeviceBuffer(workspace_size_);
    }
    auto* workspace =
        static_cast<char*>(workspace_ ? workspace_ : default_workspace_.get());
    const auto available =
        workspace_ ? workspace_size_in_bytes_ : workspace_size_;
    assert(available >= workspace_size_ &&
           "Cambricon FlashAttnVarlenFunc workspace is too small");
    auto* packed_q = workspace + q_offset_;
    auto* packed_k = workspace + k_offset_;
    auto* packed_v = workspace + v_offset_;
    auto* packed_out = workspace + out_offset_;
    auto* copy_workspace = workspace + copy_offset_;
    auto* attention_workspace = workspace + attention_offset_;
    const auto queue = static_cast<cnrtQueue_t>(stream_ ? stream_ : 0);

    INFINI_OPS_CNNL_CHECK(cnnlSetQueue(cnnl_handle_.get(), queue));
    INFINI_OPS_CNNL_CHECK(cnnlCopy_v2(cnnl_handle_.get(), q_source_desc_.get(),
                                      q.data(), packed_q_desc_.get(), packed_q,
                                      copy_workspace, copy_workspace_size_));
    CambriconGatherPagedCacheLaunch(
        queue, k.data(), packed_k, cu_seqlens_q.size(0) - 1, k.size(1),
        k.size(2), k.size(3), k.stride(0), k.stride(1), k.stride(2),
        static_cast<const int32_t*>(cu_seqlens_k.data()),
        static_cast<const int32_t*>(block_table->data()), block_table->size(1),
        k.element_size());
    CambriconGatherPagedCacheLaunch(
        queue, v.data(), packed_v, cu_seqlens_q.size(0) - 1, v.size(1),
        v.size(2), v.size(3), v.stride(0), v.stride(1), v.stride(2),
        static_cast<const int32_t*>(cu_seqlens_k.data()),
        static_cast<const int32_t*>(block_table->data()), block_table->size(1),
        v.element_size());
    INFINI_OPS_CNNL_CHECK(cnnlFlashAttentionForward_v2(
        cnnl_handle_.get(), attention_desc_.get(), packed_q_desc_.get(),
        packed_q, packed_k_desc_.get(), packed_k, packed_v_desc_.get(),
        packed_v, cu_q_desc_.get(), cu_seqlens_q.data(), cu_k_desc_.get(),
        cu_seqlens_k.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, attention_workspace, attention_workspace_size_,
        nullptr, nullptr, nullptr, nullptr, packed_out_desc_.get(),
        packed_out));
    INFINI_OPS_CNNL_CHECK(cnnlCopy_v2(
        cnnl_handle_.get(), packed_out_desc_.get(), packed_out, out_desc_.get(),
        const_cast<void*>(out.data()), copy_workspace, copy_workspace_size_));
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

  void Initialize(const Tensor& q, const Tensor& k, const Tensor& cu_seqlens_q,
                  const Tensor& block_table, const Tensor& out,
                  int64_t max_seqlen_q, int64_t max_seqlen_k,
                  const std::optional<double>& softmax_scale) {
    const auto batch = cu_seqlens_q.size(0) - 1;
    const auto max_context = block_table.size(1) * k.size(1);
    const auto packed_k_tokens = batch * max_context;
    const Tensor::Shape q_shape{q.shape()};
    const Tensor::Strides q_strides{q.strides()};
    const Tensor::Shape out_shape{out.shape()};
    const Tensor::Strides out_strides{out.strides()};
    const Tensor::Shape packed_q_shape{q.size(0), q.size(1), q.size(2)};
    const Tensor::Shape packed_kv_shape{packed_k_tokens, k.size(2), k.size(3)};
    const Tensor::Strides packed_q_strides{
        static_cast<Tensor::Stride>(q.size(1) * q.size(2)),
        static_cast<Tensor::Stride>(q.size(2)), 1};
    const Tensor::Strides packed_kv_strides{
        static_cast<Tensor::Stride>(k.size(2) * k.size(3)),
        static_cast<Tensor::Stride>(k.size(3)), 1};

    cnnl_handle_ = cnnl_utils::CreateHandle();
    q_source_desc_ =
        cnnl_utils::MakeTensorDescriptor(q.dtype(), q_shape, q_strides);
    out_desc_ =
        cnnl_utils::MakeTensorDescriptor(q.dtype(), out_shape, out_strides);
    packed_q_desc_ = cnnl_utils::MakeTensorDescriptor(q.dtype(), packed_q_shape,
                                                      packed_q_strides);
    packed_out_desc_ = cnnl_utils::MakeTensorDescriptor(
        q.dtype(), packed_q_shape, packed_q_strides);
    packed_k_desc_ = cnnl_utils::MakeTensorDescriptor(
        k.dtype(), packed_kv_shape, packed_kv_strides);
    packed_v_desc_ = cnnl_utils::MakeTensorDescriptor(
        k.dtype(), packed_kv_shape, packed_kv_strides);
    cu_q_desc_ = cnnl_utils::MakeTensorDescriptor(
        DataType::kInt32, Tensor::Shape{cu_seqlens_q.shape()},
        Tensor::Strides{cu_seqlens_q.strides()});
    cu_k_desc_ = cnnl_utils::MakeTensorDescriptor(
        DataType::kInt32, Tensor::Shape{cu_seqlens_q.shape()},
        Tensor::Strides{cu_seqlens_q.strides()});

    cnnlFlashAttentionDescriptor_t raw_descriptor = nullptr;
    INFINI_OPS_CNNL_CHECK(cnnlCreateFlashAttentionDescriptor(&raw_descriptor));
    attention_desc_.reset(raw_descriptor);
    const auto scale = static_cast<float>(softmax_scale.value_or(
        1.0 / std::sqrt(static_cast<double>(q.size(2)))));
    INFINI_OPS_CNNL_CHECK(cnnlSetFlashAttentionDescriptor_v2(
        attention_desc_.get(), CNNL_DTYPE_FLOAT,
        CNNL_COMPUTATION_HIGH_PRECISION, CNNL_ATTN_MASK_CAUSAL,
        CNNL_ATTN_TENSOR_LAYOUT_PACKED, true, false, false,
        static_cast<int>(max_seqlen_q), static_cast<int>(max_seqlen_k), 0.0F,
        scale));
    INFINI_OPS_CNNL_CHECK(cnnlGetFlashAttentionForwardWorkspaceSize_v2(
        cnnl_handle_.get(), attention_desc_.get(), packed_q_desc_.get(),
        packed_k_desc_.get(), packed_v_desc_.get(), cu_q_desc_.get(),
        cu_k_desc_.get(), nullptr, nullptr, nullptr, nullptr,
        &attention_workspace_size_));

    std::size_t q_copy_size = 0;
    std::size_t out_copy_size = 0;
    INFINI_OPS_CNNL_CHECK(
        cnnlGetCopyWorkspaceSize(cnnl_handle_.get(), q_source_desc_.get(),
                                 packed_q_desc_.get(), &q_copy_size));
    INFINI_OPS_CNNL_CHECK(
        cnnlGetCopyWorkspaceSize(cnnl_handle_.get(), packed_out_desc_.get(),
                                 out_desc_.get(), &out_copy_size));
    copy_workspace_size_ = std::max(q_copy_size, out_copy_size);

    const auto q_bytes = AlignUp(q.numel() * q.element_size());
    const auto k_bytes =
        AlignUp(packed_k_tokens * k.size(2) * k.size(3) * k.element_size());
    const auto out_bytes = AlignUp(q.numel() * q.element_size());
    q_offset_ = 0;
    k_offset_ = q_offset_ + q_bytes;
    v_offset_ = k_offset_ + k_bytes;
    out_offset_ = v_offset_ + k_bytes;
    copy_offset_ = out_offset_ + out_bytes;
    attention_offset_ = copy_offset_ + AlignUp(copy_workspace_size_);
    workspace_size_ = attention_offset_ + AlignUp(attention_workspace_size_);
  }

  cnnl_utils::Handle cnnl_handle_{};
  cnnl_utils::TensorDescriptor q_source_desc_{};
  cnnl_utils::TensorDescriptor out_desc_{};
  cnnl_utils::TensorDescriptor packed_q_desc_{};
  cnnl_utils::TensorDescriptor packed_out_desc_{};
  cnnl_utils::TensorDescriptor packed_k_desc_{};
  cnnl_utils::TensorDescriptor packed_v_desc_{};
  cnnl_utils::TensorDescriptor cu_q_desc_{};
  cnnl_utils::TensorDescriptor cu_k_desc_{};
  cambricon_varlen_detail::FlashAttentionDescriptor attention_desc_{};
  mutable cnrt_utils::DeviceBuffer default_workspace_{};
  std::size_t q_offset_{0};
  std::size_t k_offset_{0};
  std::size_t v_offset_{0};
  std::size_t out_offset_{0};
  std::size_t copy_offset_{0};
  std::size_t attention_offset_{0};
  std::size_t workspace_size_{0};
  std::size_t copy_workspace_size_{0};
  std::size_t attention_workspace_size_{0};
};

}  // namespace infini::ops

#endif
