#ifndef INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <cstdint>

#include "native/cuda/hygon/ops/fused_add_rms_norm/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kHygon>
    : public CudaFusedAddRmsNorm<Runtime<Device::Type::kHygon>> {
 public:
  using Base = CudaFusedAddRmsNorm<Runtime<Device::Type::kHygon>>;
  using Base::Base;

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float eps) const override {
    using namespace hygon_fused_rms_detail;
    if (!num_tokens_) return;
    if (dim_ == kDim && input.dtype() == DataType::kBFloat16) {
      auto x = static_cast<Pack*>(input.data());
      auto r = static_cast<Pack*>(residual.data());
      auto w = weight ? static_cast<const Pack*>(weight->data()) : nullptr;
      const auto xs = input.stride(-2), rs = residual.stride(-2);
      const auto addresses = reinterpret_cast<uintptr_t>(x) |
                             reinterpret_cast<uintptr_t>(r) |
                             reinterpret_cast<uintptr_t>(w);
      if (addresses % alignof(Pack) == 0 && xs % 8 == 0 && rs % 8 == 0) {
        auto stream = static_cast<cudaStream_t>(stream_);
        // gfx936: wider blocks favor decode; prefill has ample row parallelism.
        if (num_tokens_ < 2048 && QueryMaxThreadsPerBlock() >= 512) {
          FusedAddRmsNormVec<512><<<num_tokens_, 512, 0, stream>>>(
              x, xs / 8, r, rs / 8, w, epsilon_);
        } else {
          FusedAddRmsNormVec<128><<<num_tokens_, 128, 0, stream>>>(
              x, xs / 8, r, rs / 8, w, epsilon_);
        }
        return;
      }
    }
    Base::operator()(input, residual, weight, eps);
  }
};

}  // namespace infini::ops

#endif
