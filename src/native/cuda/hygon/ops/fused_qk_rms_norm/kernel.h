#pragma once
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/fused_qk_rms_norm/heads128.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/fused_qk_rms_norm/kernel.h"
namespace infini::ops {
template <>
class Operator<FusedQkRmsNorm, Device::Type::kHygon>
    : public CudaFusedQkRmsNorm<Runtime<Device::Type::kHygon>> {
 public:
  using CudaFusedQkRmsNorm<Runtime<Device::Type::kHygon>>::CudaFusedQkRmsNorm;
  bool capture_safe() const override { return true; }
  void operator()(Tensor q, Tensor k, Tensor qw, Tensor kw, float eps,
                  Tensor qo, Tensor ko) const override {
    // The shared constructor validates the other tensor contracts.
    if (k.dtype() != q.dtype() || !(k.device() == q.device()))
      throw std::invalid_argument(
          "FusedQkRmsNorm requires matching Q/K dtype and device");
    if (!q.size(0) || (!q.size(1) && !k.size(1))) return;
    const size_t heads = q.size(1) + k.size(1);
    if (q.size(2) == 128 && k.size(2) == 128 && heads <= 65535 &&
        q.size(0) <= UINT32_MAX &&
        (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat16)) {
      auto launch = [&](auto* type) {
        using T = std::remove_pointer_t<decltype(type)>;
        hygon_qk_norm::Heads128<T><<<dim3(q.size(0), heads), 64, 0,
                                     static_cast<cudaStream_t>(stream_)>>>(
            static_cast<const T*>(q.data()), static_cast<const T*>(k.data()),
            static_cast<const T*>(qw.data()), static_cast<const T*>(kw.data()),
            static_cast<T*>(qo.data()), static_cast<T*>(ko.data()), q.stride(0),
            q.stride(1), k.stride(0), k.stride(1), qo.stride(0), qo.stride(1),
            ko.stride(0), ko.stride(1), q.size(1), eps);
      };
      if (q.dtype() == DataType::kBFloat16)
        launch(static_cast<__nv_bfloat16*>(nullptr));
      else
        launch(static_cast<half*>(nullptr));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("Hygon fused Q/K RMSNorm launch failed");
      return;
    }
    CudaFusedQkRmsNorm<Runtime<Device::Type::kHygon>>::operator()(q, k, qw, kw,
                                                                  eps, qo, ko);
  }
};
}  // namespace infini::ops
