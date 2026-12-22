#ifndef INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/fused_add_rms_norm/packed256.cuh"
#include "native/cuda/hygon/ops/fused_add_rms_norm/wave_rms_norm.cuh"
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
  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float epsilon) const override {
    if (num_tokens_ == 0) return;
    if (dim_ == 1024 && num_tokens_ <= 32 &&
        (input.dtype() == DataType::kBFloat16 ||
         input.dtype() == DataType::kFloat16)) {
      const auto xs = input_strides_[input_strides_.size() - 2];
      const auto rs = residual_strides_[residual_strides_.size() - 2];
      const uintptr_t xb = reinterpret_cast<uintptr_t>(input.data()),
                      rb = reinterpret_cast<uintptr_t>(residual.data());
      const uintptr_t wb =
          weight ? reinterpret_cast<uintptr_t>(weight->data()) : 0;
      const uintptr_t xe = xb + 2 * ((num_tokens_ - 1) * xs + 1024),
                      re = rb + 2 * ((num_tokens_ - 1) * rs + 1024);
      const bool separate = xe <= rb || re <= xb;
      const bool independent_weight =
          !weight ||
          ((wb + 2048 <= xb || xe <= wb) && (wb + 2048 <= rb || re <= wb));
      const bool quarter = num_tokens_ <= 16 &&
                           input.dtype() == DataType::kBFloat16 && separate &&
                           independent_weight && ((xb | rb | wb) & 7u) == 0 &&
                           xs % 4 == 0 && rs % 4 == 0;
      auto launch = [&](auto* type) {
        using T = std::remove_pointer_t<decltype(type)>;
        if (quarter) {
          hygon_norm_fastbits::FusedPacked256<T, true>
              <<<num_tokens_, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<T*>(input.data()), xs,
                  static_cast<T*>(residual.data()), rs,
                  weight ? static_cast<const T*>(weight->data()) : nullptr,
                  epsilon_);
          return;
        }
        hygon_norm_retained::FusedRetained1024<T>
            <<<num_tokens_, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<T*>(input.data()),
                input_strides_[input_strides_.size() - 2],
                static_cast<T*>(residual.data()),
                residual_strides_[residual_strides_.size() - 2],
                weight ? static_cast<const T*>(weight->data()) : nullptr,
                epsilon_);
      };
      if (input.dtype() == DataType::kBFloat16)
        launch(static_cast<__nv_bfloat16*>(nullptr));
      else
        launch(static_cast<half*>(nullptr));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error(
            "Hygon retained residual RMSNorm launch failed");
      return;
    }
    if (dim_ < 1024 || dim_ > 16384 || input.dtype() == DataType::kFloat32) {
      CudaFusedAddRmsNorm::operator()(input, residual, weight, epsilon);
      return;
    }
    const auto input_address = reinterpret_cast<uintptr_t>(input.data());
    const auto residual_address = reinterpret_cast<uintptr_t>(residual.data());
    const auto weight_address =
        weight ? reinterpret_cast<uintptr_t>(weight->data()) : 0;
    const size_t input_bytes = input.numel() * sizeof(uint16_t);
    const auto overlap = [](uintptr_t a, size_t a_bytes, uintptr_t b,
                            size_t b_bytes) {
      return a <= b ? b - a < a_bytes : a - b < b_bytes;
    };
    const bool packed =
        (dim_ == 4096 || dim_ == 8192) && input.IsContiguous() &&
        residual.IsContiguous() &&
        ((input_address | residual_address | weight_address) & 15) == 0 &&
        !overlap(input_address, input_bytes, residual_address, input_bytes) &&
        (!weight || (weight->IsContiguous() &&
                     !overlap(input_address, input_bytes, weight_address,
                              dim_ * sizeof(uint16_t)) &&
                     !overlap(residual_address, input_bytes, weight_address,
                              dim_ * sizeof(uint16_t))));
    DispatchFunc<ReducedFloatTypes>(
        {static_cast<int64_t>(input.dtype())},
        [&](auto list_tag) {
          using T = TypeMapType<Device::Type::kHygon, ListGet<0>(list_tag)>;
          if (packed) {
            const auto grid = static_cast<uint32_t>(num_tokens_);
            auto stream = static_cast<cudaStream_t>(stream_);
            auto* x = static_cast<T*>(input.data());
            auto* r = static_cast<T*>(residual.data());
            if (dim_ == 4096) {
              if (weight) {
                HygonPackedRms<T, true, 4096>
                    <<<grid, kHygonRmsThreads, 0, stream>>>(
                        x, r, static_cast<const T*>(weight->data()), epsilon_);
              } else {
                HygonPackedRms<T, false, 4096>
                    <<<grid, kHygonRmsThreads, 0, stream>>>(x, r, nullptr,
                                                            epsilon_);
              }
            } else {
              if (weight) {
                HygonPackedRms<T, true, 8192>
                    <<<grid, kHygonRmsThreads, 0, stream>>>(
                        x, r, static_cast<const T*>(weight->data()), epsilon_);
              } else {
                HygonPackedRms<T, false, 8192>
                    <<<grid, kHygonRmsThreads, 0, stream>>>(x, r, nullptr,
                                                            epsilon_);
              }
            }
            return;
          }
          HygonWaveFusedAddRmsNorm<T>
              <<<static_cast<uint32_t>(num_tokens_), kHygonRmsThreads, 0,
                 static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<T*>(input.data()),
                  input_strides_[input_strides_.size() - 2],
                  static_cast<T*>(residual.data()),
                  residual_strides_[residual_strides_.size() - 2],
                  weight ? static_cast<const T*>(weight->data()) : nullptr,
                  dim_, epsilon_);
        },
        "Hygon fused add RMS norm");
  }
};

}  // namespace infini::ops

#endif
