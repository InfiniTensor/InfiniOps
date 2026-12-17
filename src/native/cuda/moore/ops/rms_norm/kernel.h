#ifndef INFINI_OPS_MOORE_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MOORE_RMS_NORM_KERNEL_H_

#include <utility>

// clang-format off
#include <musa_runtime.h>
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNorm, Device::Type::kMoore>
    : public CudaRmsNorm<Runtime<Device::Type::kMoore>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaRmsNorm<Runtime<Device::Type::kMoore>>::CudaRmsNorm;

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    int block = input.dtype() == DataType::kBFloat16 &&
                        batch_size_ * nhead_ >= 1024 && dim_ <= 4096
                    ? 128
                    : RuntimeUtils<Device::Type::kMoore>::GetOptimalBlockSize();
    if (input.dtype() == DataType::kBFloat16 && batch_size_ * nhead_ >= 64 &&
        batch_size_ * nhead_ < 1024 && dim_ <= 1024)
      block = 256;
    while (block > 128 && dim_ <= block / 2) block /= 2;
    run(input, weight, eps, out, block);
  }
};

}  // namespace infini::ops

#endif
