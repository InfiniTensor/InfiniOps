#pragma once
#include "base/fused_qk_rms_norm_rope.h"
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/fused_qk_rms_norm_rope/heads128.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<FusedQkRmsNormRope, Device::Type::kHygon>
    : public FusedQkRmsNormRope {
 public:
  using FusedQkRmsNormRope::FusedQkRmsNormRope;
  bool capture_safe() const override { return true; }
  void operator()(Tensor q, Tensor k, Tensor qw, Tensor kw, float eps,
                  Tensor positions, Tensor cos, Tensor sin) const override {
    if (!q.size(0) || !(q.size(1) + k.size(1))) return;
    auto launch = [&](auto* type) {
      using T = std::remove_pointer_t<decltype(type)>;
      hygon_qk_rope::Fused<T><<<dim3(q.size(0), q.size(1) + k.size(1)), 64, 0,
                                static_cast<cudaStream_t>(stream_)>>>(
          static_cast<const int64_t*>(positions.data()),
          static_cast<T*>(q.data()), static_cast<T*>(k.data()),
          static_cast<const T*>(cos.data()), static_cast<const T*>(sin.data()),
          static_cast<const T*>(qw.data()), static_cast<const T*>(kw.data()),
          q.size(1), q.stride(0), k.stride(0), q.stride(1), k.stride(1),
          cos.stride(0), sin.stride(0), eps);
    };
    if (q.dtype() == DataType::kBFloat16)
      launch(static_cast<__nv_bfloat16*>(nullptr));
    else
      launch(static_cast<half*>(nullptr));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon fused Q/K RMSNorm RoPE launch failed");
  }
};
}  // namespace infini::ops
