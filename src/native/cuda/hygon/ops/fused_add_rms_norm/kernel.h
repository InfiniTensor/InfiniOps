#ifndef INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/fused_add_rms_norm/packed256.cuh"
#include "native/cuda/hygon/ops/rms_norm/norm_retained.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kHygon>
    : public CudaFusedAddRmsNorm<Runtime<Device::Type::kHygon>> {
 public:
  // Construction prepares metadata; replay only launches the native kernel.
  bool capture_safe() const override { return true; }
  using CudaFusedAddRmsNorm<Runtime<Device::Type::kHygon>>::CudaFusedAddRmsNorm;
  void operator()(Tensor input, Tensor residual, const std::optional<Tensor> weight, float epsilon) const override {
    if (dim_ == 1024 && num_tokens_ <= 32 &&
        (input.dtype() == DataType::kBFloat16 || input.dtype() == DataType::kFloat16)) {
      if (!num_tokens_) return;
      const auto xs=input_strides_[input_strides_.size()-2];
      const auto rs=residual_strides_[residual_strides_.size()-2];
      const uintptr_t xb=reinterpret_cast<uintptr_t>(input.data()),rb=reinterpret_cast<uintptr_t>(residual.data());
      const uintptr_t wb=weight?reinterpret_cast<uintptr_t>(weight->data()):0;
      const uintptr_t xe=xb+2*((num_tokens_-1)*xs+1024),re=rb+2*((num_tokens_-1)*rs+1024);
      const bool separate=xe<=rb || re<=xb;
      const bool independent_weight=!weight || ((wb+2048<=xb || xe<=wb) && (wb+2048<=rb || re<=wb));
      const bool quarter=num_tokens_ <= 16 && input.dtype()==DataType::kBFloat16 && separate && independent_weight && ((xb|rb|wb)&7u)==0 && xs%4==0 && rs%4==0;
      auto launch = [&](auto* type) {
        using T = std::remove_pointer_t<decltype(type)>;
        if(quarter) {
          hygon_norm_fastbits::FusedPacked256<T,true><<<num_tokens_,256,0,static_cast<cudaStream_t>(stream_)>>>(
            static_cast<T*>(input.data()),xs,static_cast<T*>(residual.data()),rs,
            weight?static_cast<const T*>(weight->data()):nullptr,epsilon_);
          return;
        }
        hygon_norm_retained::FusedRetained1024<T><<<num_tokens_,256,0,static_cast<cudaStream_t>(stream_)>>>(
          static_cast<T*>(input.data()),input_strides_[input_strides_.size()-2],
          static_cast<T*>(residual.data()),residual_strides_[residual_strides_.size()-2],
          weight ? static_cast<const T*>(weight->data()) : nullptr,epsilon_);
      };
      if (input.dtype() == DataType::kBFloat16) launch(static_cast<__nv_bfloat16*>(nullptr));
      else launch(static_cast<half*>(nullptr));
      if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("Hygon retained residual RMSNorm launch failed");
      return;
    }
    CudaFusedAddRmsNorm<Runtime<Device::Type::kHygon>>::operator()(input,residual,weight,epsilon);
  }

};

}  // namespace infini::ops

#endif
