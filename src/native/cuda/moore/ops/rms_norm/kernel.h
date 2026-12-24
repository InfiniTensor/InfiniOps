#ifndef INFINI_OPS_MOORE_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MOORE_RMS_NORM_KERNEL_H_

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNorm, Device::Type::kMoore>
    : public CudaRmsNorm<Runtime<Device::Type::kMoore>> {
  using Base = CudaRmsNorm<Runtime<Device::Type::kMoore>>;

 public:
  using Base::Base;
  using RmsNorm::operator();

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    if (!batch_size_ || !nhead_) return;
    if (dim_ == 128) return Base::LaunchRows128(input, weight, eps, out);
    Base::operator()(input, weight, eps, out);
  }
};

}  // namespace infini::ops

#endif
