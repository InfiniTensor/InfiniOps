#pragma once

#include <cnnl_extra.h>

#include <array>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

#include "base/single_query_cached_kv_attn.h"
#include "native/cambricon/cnnl_utils.h"
#include "native/cambricon/cnrt_utils.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconSingleQueryCachedKvAttnLaunch(
    cnrtQueue_t queue, int cores, int clusters, const Tensor& q,
    const Tensor& k_cache, const Tensor& v_cache, const Tensor& block_tables,
    const Tensor& context_lens, int64_t windows_size_left, double softmax_scale,
    const std::optional<Tensor>& learnable_sink,
    const std::vector<double>& inverse_frequencies, Tensor& out);

namespace cambricon_paged_attention {

inline void Check(cnnlStatus_t status) {
  if (status != CNNL_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("Cambricon cached KV attention: ") +
                             cnnlGetErrorString(status));
  }
}

class TokenPages {
 public:
  TokenPages(Tensor q, Tensor k, Tensor v, Tensor tables, Tensor lengths,
             const std::optional<Tensor>& sink, Tensor out)
      : handle_(cnnl_utils::CreateHandle()),
        q_(Describe(q)),
        k_(Describe(k)),
        v_(Describe(v)),
        tables_(Describe(tables)),
        lengths_(Describe(lengths)),
        sink_(sink ? Describe(*sink) : nullptr),
        out_(Describe(out)),
        dimensions_{q.size(0), q.size(2), k.size(0), tables.size(1)} {
    Check(cnnlGetSingleQueryCachedKVAttnWorkspaceSize_v4(
        handle_.get(), nullptr, out_.get(), q_.get(), k_.get(), v_.get(),
        tables_.get(), static_cast<int>(dimensions_[3]), &bytes_));
  }

  size_t WorkspaceBytes() const { return bytes_; }

  void Run(cnrtQueue_t queue, Tensor q, Tensor k, Tensor v, Tensor tables,
           Tensor lengths, const std::optional<Tensor>& sink, double scale,
           void* workspace, size_t capacity, Tensor out) const {
    if (dimensions_ != std::array<size_t, 4>{q.size(0), q.size(2), k.size(0),
                                             tables.size(1)} ||
        sink.has_value() != static_cast<bool>(sink_) ||
        (workspace && capacity < bytes_)) {
      throw std::invalid_argument(
          "Cambricon cached KV attention operands changed");
    }
    if (bytes_ && !workspace && !fallback_) {
      fallback_ = cnrt_utils::AllocateDeviceBuffer(bytes_);
    }
    Check(cnnlSetQueue(handle_.get(), queue));
    Check(cnnlSingleQueryCachedKVAttn_v9(
        handle_.get(), nullptr, q_.get(), q.data(), k_.get(), k.data(),
        v_.get(), v.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, lengths_.get(),
        lengths.data(), tables_.get(), tables.data(), nullptr, nullptr, nullptr,
        nullptr, sink_.get(), sink ? sink->data() : nullptr, CNNL_QUANTIZE_NONE,
        CNNL_QUANTIZE_NONE, CNNL_QUANTIZE_NONE, CNNL_QUANTIZE_NONE, 1,
        static_cast<int>(dimensions_[3]), -1, -1, 512, 512,
        static_cast<float>(scale), false, CNNL_DTYPE_FLOAT,
        CNNL_ATTN_MASK_CAUSAL, workspace ? workspace : fallback_.get(), bytes_,
        out_.get(), out.data(), nullptr, nullptr, nullptr, nullptr));
  }

 private:
  static cnnl_utils::TensorDescriptor Describe(const Tensor& tensor) {
    const auto shape = tensor.shape();
    const auto strides = tensor.strides();
    return cnnl_utils::MakeTensorDescriptor(
        tensor.dtype(), Tensor::Shape(shape.begin(), shape.end()),
        Tensor::Strides(strides.begin(), strides.end()));
  }

  cnnl_utils::Handle handle_;
  cnnl_utils::TensorDescriptor q_, k_, v_, tables_, lengths_, sink_, out_;
  std::array<size_t, 4> dimensions_;
  size_t bytes_{};
  mutable cnrt_utils::DeviceBuffer fallback_;
};

}  // namespace cambricon_paged_attention

template <>
class Operator<SingleQueryCachedKvAttn, Device::Type::kCambricon>
    : public SingleQueryCachedKvAttn {
 public:
  static bool supports(Tensor q, Tensor k_cache, Tensor v_cache,
                       Tensor block_tables, Tensor context_lens,
                       int64_t windows_size_left, double softmax_scale,
                       std::optional<Tensor> learnable_sink,
                       const std::vector<double> inverse_frequencies,
                       Tensor out) {
    const auto device = q.device();
    const auto usable = [&](const Tensor& tensor) {
      return tensor.device() == device && tensor.IsContiguous() &&
             tensor.numel() != 0 && tensor.data() != nullptr;
    };
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        !usable(q) || !usable(k_cache) || !usable(v_cache) ||
        !usable(block_tables) || !usable(context_lens) || !usable(out) ||
        q.ndim() != 4 || q.size(1) != 1 || k_cache.ndim() != 4 ||
        k_cache.size(2) != 1 || k_cache.size(3) != q.size(3) ||
        v_cache.shape() != k_cache.shape() || out.shape() != q.shape() ||
        k_cache.dtype() != q.dtype() || v_cache.dtype() != q.dtype() ||
        out.dtype() != q.dtype() || block_tables.ndim() != 2 ||
        block_tables.size(0) != q.size(0) ||
        block_tables.dtype() != DataType::kInt32 ||
        context_lens.shape() != Tensor::Shape{q.size(0)} ||
        (context_lens.dtype() != DataType::kInt32 &&
         context_lens.dtype() != DataType::kInt64) ||
        (!UsesTokenPages(q, k_cache, context_lens, windows_size_left,
                         inverse_frequencies) &&
         (windows_size_left < 0 || windows_size_left >= 256 ||
          static_cast<size_t>(windows_size_left) >= k_cache.size(1))) ||
        !std::isfinite(softmax_scale) || softmax_scale <= 0 ||
        inverse_frequencies.size() > 32 ||
        inverse_frequencies.size() * 2 > q.size(3)) {
      return false;
    }
    const auto dim = q.size(3);
    if (dim < 64 || dim > 512 || (dim & (dim - 1)) != 0 ||
        (q.dtype() != DataType::kFloat16 && q.dtype() != DataType::kBFloat16 &&
         q.dtype() != DataType::kFloat32)) {
      return false;
    }
    return !learnable_sink ||
           (usable(*learnable_sink) &&
            learnable_sink->shape() == Tensor::Shape{q.size(2)} &&
            learnable_sink->dtype() == DataType::kFloat32);
  }

  Operator(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_tables,
           Tensor context_lens, int64_t windows_size_left, double softmax_scale,
           std::optional<Tensor> learnable_sink,
           const std::vector<double> inverse_frequencies, Tensor out)
      : SingleQueryCachedKvAttn(q, k_cache, v_cache, block_tables, context_lens,
                                windows_size_left, softmax_scale,
                                learnable_sink, inverse_frequencies, out) {
    if (UsesTokenPages(q, k_cache, context_lens, windows_size_left,
                       inverse_frequencies)) {
      token_pages_.emplace(q, k_cache, v_cache, block_tables, context_lens,
                           learnable_sink, out);
    } else {
      cnrt_utils::GetLaunchConfig(q.device(), &cores_, &clusters_);
    }
  }

  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override {
    return token_pages_ ? token_pages_->WorkspaceBytes() : 0;
  }

  void operator()(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_tables,
                  Tensor context_lens, int64_t windows_size_left,
                  double softmax_scale, std::optional<Tensor> learnable_sink,
                  const std::vector<double> inverse_frequencies,
                  Tensor out) const override {
    if (!supports(q, k_cache, v_cache, block_tables, context_lens,
                  windows_size_left, softmax_scale, learnable_sink,
                  inverse_frequencies, out)) {
      throw std::invalid_argument(
          "Invalid Cambricon single-query paged attention arguments");
    }
    const bool use_token_pages = UsesTokenPages(
        q, k_cache, context_lens, windows_size_left, inverse_frequencies);
    if (use_token_pages != token_pages_.has_value()) {
      throw std::invalid_argument(
          "Cambricon cached KV attention prepared path changed");
    }
    if (token_pages_) {
      token_pages_->Run(static_cast<cnrtQueue_t>(stream_), q, k_cache, v_cache,
                        block_tables, context_lens, learnable_sink,
                        softmax_scale, workspace_, workspace_size_in_bytes_,
                        out);
      return;
    }
    CambriconSingleQueryCachedKvAttnLaunch(
        static_cast<cnrtQueue_t>(stream_), cores_, clusters_, q, k_cache,
        v_cache, block_tables, context_lens, windows_size_left, softmax_scale,
        learnable_sink, inverse_frequencies, out);
  }

 private:
  static bool UsesTokenPages(Tensor q, Tensor k, Tensor lengths, int64_t window,
                             const std::vector<double>& inverse_frequencies) {
    return k.size(1) == 1 && window == -1 && q.size(3) == 512 &&
           q.dtype() == DataType::kBFloat16 &&
           lengths.dtype() == DataType::kInt32 && inverse_frequencies.empty();
  }

  std::optional<cambricon_paged_attention::TokenPages> token_pages_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
