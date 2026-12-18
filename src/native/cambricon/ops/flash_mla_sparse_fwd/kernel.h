#pragma once

#include <cnnl_extra.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

#include "base/flash_mla_sparse_fwd.h"
#include "native/cambricon/cnnl_utils.h"
#include "native/cambricon/cnrt_utils.h"

namespace infini::ops {
namespace flash_mla_sparse {

inline void Check(cnnlStatus_t status, const char* call) {
  if (status != CNNL_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(call) + ": " +
                             cnnlGetErrorString(status));
  }
}

struct DescriptorDeleter {
  void operator()(cnnlDeepSeekSparseAttentionDescriptor_t desc) const noexcept {
    (void)cnnlDestroyDeepSeekSparseAttentionDescriptor(desc);
  }
};

using Descriptor = std::unique_ptr<
    std::remove_pointer_t<cnnlDeepSeekSparseAttentionDescriptor_t>,
    DescriptorDeleter>;

inline Descriptor MakeDescriptor() {
  cnnlDeepSeekSparseAttentionDescriptor_t desc{};
  Check(cnnlCreateDeepSeekSparseAttentionDescriptor(&desc),
        "cnnlCreateDeepSeekSparseAttentionDescriptor");
  Descriptor owned{desc};
  Check(cnnlSetDeepSeekSparseAttentionDescriptor(desc, CNNL_DTYPE_FLOAT),
        "cnnlSetDeepSeekSparseAttentionDescriptor");
  return owned;
}

}  // namespace flash_mla_sparse

template <>
class Operator<FlashMlaSparseFwd, Device::Type::kCambricon>
    : public FlashMlaSparseFwd {
 public:
  static bool supports(Tensor q, Tensor kv, Tensor indices,
                       const std::optional<Tensor>& attn_sink,
                       const std::optional<Tensor>& topk_length,
                       double sm_scale, int64_t d_v, Tensor out,
                       Tensor max_logits, Tensor lse) {
    const auto device = q.device();
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        q.ndim() != 3 || kv.ndim() != 3 || indices.ndim() != 3 || d_v != 512 ||
        kv.size(1) != 1) {
      return false;
    }
    const auto rows = q.size(0), heads = q.size(1), dim = q.size(2);
    const auto topk = indices.size(2);
    if ((dim != 512 && dim != 576) || kv.size(2) != dim ||
        indices.shape() != Tensor::Shape{rows, 1, topk} || heads % 8 != 0 ||
        topk % 32 != 0 || !std::isfinite(sm_scale) ||
        std::abs(sm_scale - 1.0 / std::sqrt(static_cast<double>(dim))) > 1e-8) {
      return false;
    }
    const auto usable = [device](const Tensor& t) {
      if (t.device() != device || !t.data() || !t.numel() ||
          !t.IsContiguous()) {
        return false;
      }
      return std::all_of(t.shape().begin(), t.shape().end(),
                         [](size_t size) { return size <= INT_MAX; });
    };
    for (const auto& t : {q, kv, indices, out, max_logits, lse}) {
      if (!usable(t)) return false;
    }
    const auto dtype = q.dtype();
    const Tensor::Shape stat_shape{rows, heads};
    return (dtype == DataType::kBFloat16 || dtype == DataType::kFloat16) &&
           kv.dtype() == dtype && out.dtype() == dtype &&
           out.shape() == Tensor::Shape{rows, heads, 512} &&
           indices.dtype() == DataType::kInt32 &&
           max_logits.shape() == stat_shape && lse.shape() == stat_shape &&
           max_logits.dtype() == DataType::kFloat32 &&
           lse.dtype() == DataType::kFloat32 &&
           (!attn_sink ||
            (usable(*attn_sink) && attn_sink->shape() == Tensor::Shape{heads} &&
             attn_sink->dtype() == DataType::kFloat32)) &&
           (!topk_length || (usable(*topk_length) &&
                             topk_length->shape() == Tensor::Shape{rows} &&
                             topk_length->dtype() == DataType::kInt32));
  }

  Operator(Tensor q, Tensor kv, Tensor indices, std::optional<Tensor> attn_sink,
           std::optional<Tensor> topk_length, double sm_scale, int64_t d_v,
           Tensor out, Tensor max_logits, Tensor lse)
      : FlashMlaSparseFwd(q, kv, indices, attn_sink, topk_length, sm_scale, d_v,
                          out, max_logits, lse) {
    if (!supports(q, kv, indices, attn_sink, topk_length, sm_scale, d_v, out,
                  max_logits, lse)) {
      throw std::invalid_argument(
          "Unsupported Cambricon FlashMLA sparse operands");
    }
    device_ = q.device();
    dtype_ = q.dtype();
    geometry_ = {q.size(0), q.size(1), q.size(2), kv.size(0), indices.size(2)};
    handle_ = cnnl_utils::CreateHandle();
    desc_ = flash_mla_sparse::MakeDescriptor();
    q_ = MakeTensorDescriptor(q);
    kv_ = MakeTensorDescriptor(kv);
    indices_ = MakeTensorDescriptor(indices);
    out_ = MakeTensorDescriptor(out);
    max_logits_ = MakeTensorDescriptor(max_logits);
    lse_ = MakeTensorDescriptor(lse);
    if (attn_sink) sink_ = MakeTensorDescriptor(*attn_sink);
    if (topk_length) lengths_ = MakeTensorDescriptor(*topk_length);
    flash_mla_sparse::Check(
        cnnlGetDeepSeekSparseAttentionForwardWorkspaceSize(
            handle_.get(), desc_.get(), q_.get(), kv_.get(), indices_.get(),
            out_.get(), &bytes_),
        "cnnlGetDeepSeekSparseAttentionForwardWorkspaceSize");
  }

  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override { return bytes_; }

  void operator()(Tensor q, Tensor kv, Tensor indices,
                  std::optional<Tensor> attn_sink,
                  std::optional<Tensor> topk_length, double sm_scale,
                  int64_t d_v, Tensor out, Tensor max_logits,
                  Tensor lse) const override {
    if (!supports(q, kv, indices, attn_sink, topk_length, sm_scale, d_v, out,
                  max_logits, lse) ||
        q.device() != device_ || q.dtype() != dtype_ ||
        std::array<size_t, 5>{q.size(0), q.size(1), q.size(2), kv.size(0),
                              indices.size(2)} != geometry_ ||
        attn_sink.has_value() != static_cast<bool>(sink_) ||
        topk_length.has_value() != static_cast<bool>(lengths_) ||
        (workspace_ && workspace_size_in_bytes_ < bytes_)) {
      throw std::invalid_argument(
          "Cambricon FlashMLA sparse prepared operands changed");
    }
    if (bytes_ && !workspace_ && !default_workspace_) {
      default_workspace_ = cnrt_utils::AllocateDeviceBuffer(bytes_);
    }
    using flash_mla_sparse::Check;
    Check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(stream_)),
          "cnnlSetQueue");
    Check(cnnlDeepSeekSparseAttentionForward(
              handle_.get(), desc_.get(), q_.get(), q.data(), kv_.get(),
              kv.data(), indices_.get(), indices.data(), lengths_.get(),
              topk_length ? topk_length->data() : nullptr, sink_.get(),
              attn_sink ? attn_sink->data() : nullptr, 0,
              workspace_ ? workspace_ : default_workspace_.get(),
              max_logits_.get(), max_logits.data(), lse_.get(), lse.data(),
              nullptr, nullptr, out_.get(), out.data()),
          "cnnlDeepSeekSparseAttentionForward");
  }

 private:
  static cnnl_utils::TensorDescriptor MakeTensorDescriptor(
      const Tensor& tensor) {
    const auto shape = tensor.shape();
    const auto strides = tensor.strides();
    return cnnl_utils::MakeTensorDescriptor(
        tensor.dtype(), Tensor::Shape(shape.begin(), shape.end()),
        Tensor::Strides(strides.begin(), strides.end()));
  }

  Device device_{Device::Type::kCambricon};
  DataType dtype_{};
  std::array<size_t, 5> geometry_{};
  cnnl_utils::Handle handle_;
  flash_mla_sparse::Descriptor desc_;
  cnnl_utils::TensorDescriptor q_, kv_, indices_, out_, lengths_, sink_,
      max_logits_, lse_;
  mutable cnrt_utils::DeviceBuffer default_workspace_;
  size_t bytes_{};
};

}  // namespace infini::ops
