#pragma once

#include <cmath>
#include <stdexcept>

#include "base/fused_compress_single_kv.h"
#include "native/cambricon/cnrt_utils.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconCompressSingleKvLaunch(
    cnrtQueue_t queue, int cores, int clusters, Tensor kv, Tensor score,
    Tensor position, Tensor ape, Tensor gamma, Tensor sin, Tensor cos,
    Tensor slot_mapping, Tensor kv_cache, float eps, Tensor state_cache,
    Tensor state_bt, std::optional<Tensor> cu_query_len, int64_t proposals);

template <>
class Operator<FusedCompressSingleKv, Device::Type::kCambricon>
    : public FusedCompressSingleKv {
 public:
  static bool supports(Tensor kv, Tensor score, Tensor position, Tensor ape,
                       Tensor gamma, Tensor sin, Tensor cos,
                       std::optional<Tensor> hadamard_matrix,
                       Tensor slot_mapping, Tensor kv_cache,
                       std::optional<Tensor> kv_cache_scale, double eps,
                       bool overlap, bool rotate, Tensor state_cache,
                       std::optional<Tensor> state_bt, int64_t state_width,
                       int64_t state_block_size,
                       std::optional<Tensor> cu_query_len,
                       int64_t speculative_tokens) {
    const auto device = kv.device();
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        !state_bt || hadamard_matrix || kv_cache_scale || rotate ||
        (speculative_tokens != 0 && speculative_tokens != 3 &&
         speculative_tokens != 2) ||
        !std::isfinite(static_cast<float>(eps)) ||
        static_cast<float>(eps) <= 0 || kv.ndim() != 2 || ape.ndim() != 2 ||
        gamma.ndim() != 1 || sin.ndim() != 2 || kv_cache.ndim() != 3 ||
        state_cache.ndim() != 3 || state_bt->ndim() != 2) {
      return false;
    }
    // The projection stores keys and scores in separate column ranges.
    // Accept each row stride independently but keep dense columns.
    for (const auto& input : {kv, score}) {
      if (input.device() != device || !input.data() || !input.numel() ||
          input.ndim() != 2 || input.stride(1) != 1 ||
          input.stride(0) < static_cast<int64_t>(input.size(1)))
        return false;
    }
    for (const auto& tensor : {position, ape, gamma, sin, cos, slot_mapping,
                               kv_cache, state_cache, *state_bt}) {
      if (tensor.device() != device || !tensor.data() || !tensor.numel() ||
          !tensor.IsContiguous())
        return false;
    }
    const auto rows = kv.size(0), width = kv.size(1), dim = gamma.size(0);
    const auto requests = state_bt->size(0);
    const auto indices = [](const Tensor& t) {
      return t.dtype() == DataType::kInt32 || t.dtype() == DataType::kInt64;
    };
    return (dim == 128 || dim == 512) && width == (overlap ? 2 : 1) * dim &&
           state_width == static_cast<int64_t>(width) &&
           state_block_size == static_cast<int64_t>(state_cache.size(1)) &&
           (speculative_tokens < 2 || state_block_size != 4 ||
            state_cache.size(0) == 4 * kv_cache.size(0)) &&
           state_cache.size(2) == 2 * width && kv_cache.size(2) == dim &&
           ape.shape() ==
               Tensor::Shape{overlap ? size_t{4} : size_t{128}, width} &&
           score.shape() == kv.shape() && cos.shape() == sin.shape() &&
           sin.size(1) == 32 && position.shape() == Tensor::Shape{rows} &&
           slot_mapping.shape() == Tensor::Shape{rows} &&
           kv.dtype() == DataType::kBFloat16 && score.dtype() == kv.dtype() &&
           gamma.dtype() == kv.dtype() && kv_cache.dtype() == kv.dtype() &&
           ape.dtype() == DataType::kFloat32 &&
           state_cache.dtype() == ape.dtype() && sin.dtype() == ape.dtype() &&
           cos.dtype() == ape.dtype() &&
           state_bt->dtype() == DataType::kInt32 && indices(position) &&
           indices(slot_mapping) &&
           (cu_query_len
                ? cu_query_len->device() == device &&
                      cu_query_len->IsContiguous() && cu_query_len->data() &&
                      cu_query_len->dtype() == DataType::kInt32 &&
                      cu_query_len->shape() == Tensor::Shape{requests + 1}
                : requests == rows);
  }

  Operator(Tensor kv, Tensor score, Tensor position, Tensor ape, Tensor gamma,
           Tensor sin, Tensor cos, std::optional<Tensor> hadamard_matrix,
           Tensor slot_mapping, Tensor kv_cache,
           std::optional<Tensor> kv_cache_scale, double eps, bool overlap,
           bool rotate, Tensor state_cache, std::optional<Tensor> state_bt,
           int64_t state_width, int64_t state_block_size,
           std::optional<Tensor> cu_query_len, int64_t speculative_tokens)
      : FusedCompressSingleKv(kv, score, position, ape, gamma, sin, cos,
                              hadamard_matrix, slot_mapping, kv_cache,
                              kv_cache_scale, eps, overlap, rotate, state_cache,
                              state_bt, state_width, state_block_size,
                              cu_query_len, speculative_tokens),
        device_(kv.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor kv, Tensor score, Tensor position, Tensor ape,
                  Tensor gamma, Tensor sin, Tensor cos,
                  std::optional<Tensor> hadamard_matrix, Tensor slot_mapping,
                  Tensor kv_cache, std::optional<Tensor> kv_cache_scale,
                  double eps, bool overlap, bool rotate, Tensor state_cache,
                  std::optional<Tensor> state_bt, int64_t state_width,
                  int64_t state_block_size, std::optional<Tensor> cu_query_len,
                  int64_t speculative_tokens) const override {
    if (kv.device() != device_ ||
        !supports(kv, score, position, ape, gamma, sin, cos, hadamard_matrix,
                  slot_mapping, kv_cache, kv_cache_scale, eps, overlap, rotate,
                  state_cache, state_bt, state_width, state_block_size,
                  cu_query_len, speculative_tokens)) {
      throw std::invalid_argument(
          "Unsupported Cambricon paged compressor operands");
    }
    CambriconCompressSingleKvLaunch(
        static_cast<cnrtQueue_t>(stream_), cores_, clusters_, kv, score,
        position, ape, gamma, sin, cos, slot_mapping, kv_cache,
        static_cast<float>(eps), state_cache, *state_bt, cu_query_len,
        speculative_tokens);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
