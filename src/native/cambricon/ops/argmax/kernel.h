#ifndef INFINI_OPS_CAMBRICON_ARGMAX_KERNEL_H_
#define INFINI_OPS_CAMBRICON_ARGMAX_KERNEL_H_

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>

#include "base/argmax.h"
#include "native/cambricon/cnrt_utils.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconArgmaxLaunch(cnrtQueue_t queue, cnrtDim3_t grid,
                           const void* input, int64_t* output,
                           uint32_t* partials, int32_t rows, int32_t columns,
                           int32_t shards, size_t item_bytes,
                           uint32_t positive_infinity);

template <>
class Operator<Argmax, Device::Type::kCambricon> : public Argmax {
 public:
  static bool supports(const Tensor x, const std::optional<int64_t> dim,
                       bool keepdim, const Tensor y) {
    const auto dtype = x.dtype();
    if (x.device().type() != Device::Type::kCambricon ||
        x.device().index() < 0 ||
        (dtype != DataType::kFloat32 && dtype != DataType::kBFloat16 &&
         dtype != DataType::kFloat16) ||
        !x.numel() || x.numel() > INT_MAX || !x.IsContiguous() || !x.data() ||
        x.device() != y.device() || y.dtype() != DataType::kInt64 ||
        !y.IsContiguous() || !y.data()) {
      return false;
    }
    if (!dim) {
      if (keepdim || y.ndim() != 0) return false;
    } else {
      if (x.ndim() != 2 || (*dim != -1 && *dim != 1)) return false;
      if (keepdim) {
        if (y.ndim() != 2 || y.size(0) != x.size(0) || y.size(1) != 1)
          return false;
      } else if (y.ndim() != 1 || y.size(0) != x.size(0)) {
        return false;
      }
    }
    const auto a = reinterpret_cast<uintptr_t>(x.data());
    const auto b = reinterpret_cast<uintptr_t>(y.data());
    const size_t item_bytes = dtype == DataType::kFloat32 ? 4 : 2;
    if (a % item_bytes || b % alignof(int64_t)) return false;
    return b > a ? b - a >= x.numel() * item_bytes
                 : a - b >= y.numel() * sizeof(int64_t);
  }

  Operator(const Tensor x, const std::optional<int64_t> dim, bool keepdim,
           Tensor y)
      : Argmax(x, dim, keepdim, y),
        rows_(dim ? static_cast<int32_t>(x.size(0)) : 1),
        columns_(dim ? static_cast<int32_t>(x.size(1))
                     : static_cast<int32_t>(x.numel())) {
    int cores = 0;
    int clusters = 0;
    cnrt_utils::GetLaunchConfig(x.device(), &cores, &clusters);
    if (cores < 1 || clusters < 1)
      throw std::runtime_error(
          "Cambricon Argmax could not query device topology");
    grid_ = {static_cast<unsigned>(cores), static_cast<unsigned>(clusters), 1};
    const int cores_per_row = std::max(1, cores * clusters / rows_);
    constexpr int chunk_elements = 1024;
    shards_ = std::min(cores_per_row, (columns_ - 1) / chunk_elements + 1);
    default_workspace_ =
        cnrt_utils::AllocateDeviceBuffer(workspace_size_in_bytes());
  }

  // Argmax launches only device kernels using its preallocated workspace.
  bool capture_safe() const override { return true; }

  size_t workspace_size_in_bytes() const override {
    return shards_ > 1
               ? static_cast<size_t>(rows_) * shards_ * 2 * sizeof(uint32_t)
               : 0;
  }

  void operator()(const Tensor x, const std::optional<int64_t> dim,
                  bool keepdim, Tensor y) const override {
    if (!supports(x, dim, keepdim, y) || x.shape() != input_shape_ ||
        x.strides() != input_strides_ || x.dtype() != input_type_ ||
        y.shape() != out_shape_ || y.strides() != out_strides_ ||
        y.dtype() != out_type_ || x.device().index() != device_index_ ||
        dim != dim_ || keepdim != keepdim_ ||
        (workspace_ && workspace_size_in_bytes_ < workspace_size_in_bytes())) {
      throw std::invalid_argument(
          "Cambricon Argmax prepared tensor metadata or workspace changed");
    }
    const size_t item_bytes = input_type_ == DataType::kFloat32 ? 4 : 2;
    constexpr uint32_t fp32_infinity = 0x7f800000U;
    constexpr uint32_t bf16_infinity = 0x7f80U;
    constexpr uint32_t fp16_infinity = 0x7c00U;
    const uint32_t infinity = input_type_ == DataType::kFloat32 ? fp32_infinity
                              : input_type_ == DataType::kBFloat16
                                  ? bf16_infinity
                                  : fp16_infinity;
    auto* partials = static_cast<uint32_t*>(
        workspace_ ? workspace_ : default_workspace_.get());
    CambriconArgmaxLaunch(static_cast<cnrtQueue_t>(stream_), grid_, x.data(),
                          static_cast<int64_t*>(y.data()), partials, rows_,
                          columns_, shards_, item_bytes, infinity);
  }

 private:
  int32_t rows_;
  int32_t columns_;
  int32_t shards_;
  cnrtDim3_t grid_{};
  cnrt_utils::DeviceBuffer default_workspace_;
};

}  // namespace infini::ops
#endif
