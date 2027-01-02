#ifndef INFINI_OPS_NVIDIA_ADD_KERNEL_H_
#define INFINI_OPS_NVIDIA_ADD_KERNEL_H_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/add/kernel.h"

namespace infini::ops::nvidia_add_detail {
void LaunchAddBf16Vec8(const void* a, const void* b, void* out, float alpha,
                       std::size_t count, cudaStream_t stream);
}  // namespace infini::ops::nvidia_add_detail

namespace infini::ops {

template <>
class Operator<Add, Device::Type::kNvidia>
    : public CudaAdd<Runtime<Device::Type::kNvidia>> {
 public:
  using Base = CudaAdd<Runtime<Device::Type::kNvidia>>;
  using Base::Base;
  // All dispatched types use kernels and constructor-owned metadata on replay.
  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor other, const double alpha,
                  Tensor out) const override {
    if (output_size_ == 0) return;
    const bool fast_bf16 =
        is_out_contiguous_ && is_input_contiguous_ && is_other_contiguous_ &&
        input_shape_ == out_shape_ && other_shape_ == out_shape_ &&
        out_type_ == DataType::kBFloat16 &&
        input.dtype() == DataType::kBFloat16 &&
        other.dtype() == DataType::kBFloat16 && (output_size_ % 8 == 0) &&
        (reinterpret_cast<std::uintptr_t>(input.data()) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(other.data()) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(out.data()) % 16 == 0);
    if (fast_bf16) {
      auto cuda_stream = static_cast<cudaStream_t>(stream_ ? stream_ : nullptr);
      nvidia_add_detail::LaunchAddBf16Vec8(
          input.data(), other.data(), out.data(), static_cast<float>(alpha),
          output_size_, cuda_stream);
      return;
    }
    Base::operator()(input, other, alpha, out);
  }
};

}  // namespace infini::ops

#endif
