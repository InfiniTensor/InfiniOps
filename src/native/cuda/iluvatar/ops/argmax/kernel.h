#pragma once

#include <climits>

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/argmax/kernel.h"

namespace infini::ops {

template <>
class Operator<Argmax, Device::Type::kIluvatar>
    : public CudaArgmax<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaArgmax<Runtime<Device::Type::kIluvatar>>::CudaArgmax;

  static bool supports(const Tensor input, std::optional<int64_t> dim,
                       bool keepdim, const Tensor out) {
    return !dim && !keepdim &&
           input.device().type() == Device::Type::kIluvatar &&
           input.device() == out.device() && input.IsContiguous() &&
           input.numel() > 0 && input.numel() <= INT_MAX &&
           (input.dtype() == DataType::kFloat16 ||
            input.dtype() == DataType::kBFloat16 ||
            input.dtype() == DataType::kFloat32) &&
           out.ndim() == 0 && out.dtype() == DataType::kInt64;
  }
};

}  // namespace infini::ops
