#ifndef INFINI_OPS_MARS_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/ops/fused_add_rms_norm/residual.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kMars>
    : public CudaFusedAddRmsNorm<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaFusedAddRmsNorm<Runtime<Device::Type::kMars>>::CudaFusedAddRmsNorm;

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float epsilon) const override {
    if ((dim_ == 4096 || dim_ == 8192) && num_tokens_ > 0 &&
        num_tokens_ <= 65536 && weight &&
        input.dtype() == DataType::kBFloat16 && input.IsContiguous() &&
        residual.IsContiguous() && weight->IsContiguous() &&
        !((reinterpret_cast<uintptr_t>(input.data()) |
           reinterpret_cast<uintptr_t>(residual.data()) |
           reinterpret_cast<uintptr_t>(weight->data())) &
          15)) {
      using B = __hpcc_bfloat16;
      auto* x = static_cast<B*>(input.data());
      auto* r = static_cast<B*>(residual.data());
      const auto* w = static_cast<const B*>(weight->data());
      auto stream = static_cast<hcStream_t>(stream_);
      if (dim_ == 8192) {
        MarsResidual<1024><<<num_tokens_, 1024, 0, stream>>>(x, r, w, epsilon_);
      } else {
        MarsResidual<512><<<num_tokens_, 512, 0, stream>>>(x, r, w, epsilon_);
      }
      return;
    }
    CudaFusedAddRmsNorm<Runtime<Device::Type::kMars>>::operator()(
        input, residual, weight, epsilon);
  }
};

}  // namespace infini::ops

#endif
