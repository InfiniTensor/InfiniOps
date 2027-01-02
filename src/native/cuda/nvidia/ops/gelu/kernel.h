#ifndef INFINI_OPS_NVIDIA_GELU_KERNEL_H_
#define INFINI_OPS_NVIDIA_GELU_KERNEL_H_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/gelu/kernel.h"

namespace infini::ops::nvidia_gelu_detail {
void LaunchGeluTanhBf16Vec8(const void* input, void* out, std::size_t count,
                            cudaStream_t stream);
}  // namespace infini::ops::nvidia_gelu_detail

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kNvidia>
    : public CudaGelu<Runtime<Device::Type::kNvidia>> {
 public:
  using Base = CudaGelu<Runtime<Device::Type::kNvidia>>;
  using Base::Base;
  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    if (output_size_ == 0) return;
    if (approximate == "tanh" && is_input_contiguous_ && is_out_contiguous_ &&
        out_type_ == DataType::kBFloat16 &&
        input.dtype() == DataType::kBFloat16 && (output_size_ % 8 == 0) &&
        (reinterpret_cast<std::uintptr_t>(input.data()) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(out.data()) % 16 == 0)) {
      auto cuda_stream = static_cast<cudaStream_t>(stream_ ? stream_ : nullptr);
      nvidia_gelu_detail::LaunchGeluTanhBf16Vec8(input.data(), out.data(),
                                                 output_size_, cuda_stream);
      return;
    }
    Base::operator()(input, approximate, out);
  }
};

}  // namespace infini::ops

#endif
