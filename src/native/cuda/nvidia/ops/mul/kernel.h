#ifndef INFINI_OPS_NVIDIA_MUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_MUL_KERNEL_H_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/ops/mul/scalar.h"
#include "native/cuda/ops/mul/scalar_provider.h"

namespace infini::ops::nvidia_mul_detail {
void LaunchMulBf16Vec8(const void* a, const void* b, void* out,
                       std::size_t count, cudaStream_t stream);
void LaunchMulBf16BroadcastScalarVec8(const void* a, const void* b_scalar,
                                      void* out, std::size_t count,
                                      cudaStream_t stream);
}  // namespace infini::ops::nvidia_mul_detail

namespace infini::ops {

template <>
class Operator<Mul, Device::Type::kNvidia>
    : public CudaScalarMulProvider<Runtime<Device::Type::kNvidia>,
                                   NvidiaScalarMul> {
 public:
  using Base =
      CudaScalarMulProvider<Runtime<Device::Type::kNvidia>, NvidiaScalarMul>;
  using Base::Base;
  using Base::operator();

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    if (output_size_ == 0) return;
    if (is_out_contiguous_ && is_input_contiguous_ &&
        input_shape_ == out_shape_ && out_type_ == DataType::kBFloat16 &&
        input.dtype() == DataType::kBFloat16 &&
        other.dtype() == DataType::kBFloat16 && (output_size_ % 8 == 0) &&
        (reinterpret_cast<std::uintptr_t>(input.data()) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(out.data()) % 16 == 0)) {
      auto cuda_stream = static_cast<cudaStream_t>(stream_ ? stream_ : nullptr);
      if (is_other_contiguous_ && other_shape_ == out_shape_ &&
          (reinterpret_cast<std::uintptr_t>(other.data()) % 16 == 0)) {
        nvidia_mul_detail::LaunchMulBf16Vec8(
            input.data(), other.data(), out.data(), output_size_, cuda_stream);
        return;
      }
      if (other.numel() == 1) {
        nvidia_mul_detail::LaunchMulBf16BroadcastScalarVec8(
            input.data(), other.data(), out.data(), output_size_, cuda_stream);
        return;
      }
    }
    Base::operator()(input, other, out);
  }
};

}  // namespace infini::ops

#endif
