#ifndef INFINI_OPS_MOORE_MUL_KERNEL_H_
#define INFINI_OPS_MOORE_MUL_KERNEL_H_

#include <utility>

// clang-format off
#include "native/cuda/moore/polyfills.cuh"
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/mul/kernel.h"

namespace infini::ops {

namespace moore_mul_detail {
// Contiguous row scales in the residual W8A8 projection. Avoid computing
// generic broadcast offsets for each scalar.
static __global__ void ScaleRows(const float4* x, const float* scale,
                                 float4* y) {
  const int row = blockIdx.x / 4;
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  const float v = scale[row];
  const auto a = x[i];
  y[i] = make_float4(a.x * v, a.y * v, a.z * v, a.w * v);
}
}  // namespace moore_mul_detail
template <>
class Operator<Mul, Device::Type::kMoore>
    : public CudaMul<Runtime<Device::Type::kMoore>> {
 public:
  bool capture_safe() const override { return true; }
  using Base = CudaMul<Runtime<Device::Type::kMoore>>;
  using Base::Base;
  using Base::operator();
  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    if (!scalar_mode_ && input.ndim() == 2 && input.size(0) > 0 &&
        input.size(0) <= 32768 && input.size(1) == 4096 &&
        other.shape() == Tensor::Shape{input.size(0), 1} &&
        out.shape() == input.shape() && input.dtype() == DataType::kFloat32 &&
        input.dtype() == other.dtype() && out.dtype() == input.dtype() &&
        input.IsContiguous() && other.IsContiguous() && out.IsContiguous() &&
        (reinterpret_cast<uintptr_t>(input.data()) |
         reinterpret_cast<uintptr_t>(out.data())) %
                16 ==
            0) {
      moore_mul_detail::ScaleRows<<<input.size(0) * 4, 256, 0,
                                    static_cast<musaStream_t>(stream_)>>>(
          static_cast<const float4*>(input.data()),
          static_cast<const float*>(other.data()),
          static_cast<float4*>(out.data()));
      const auto status = musaGetLastError();
      if (status != musaSuccess)
        throw std::runtime_error(musaGetErrorString(status));
      return;
    }
    Base::operator()(input, other, out);
  }
};

}  // namespace infini::ops

#endif
