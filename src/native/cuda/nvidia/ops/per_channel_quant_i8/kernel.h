#pragma once
#include <stdexcept>

#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/per_channel_quant_i8/kernel.h"
namespace infini::ops::nvidia_per_channel_i8_detail {
void Launch(const void*, std::int8_t*, float*, DataType, std::size_t,
            std::size_t, cudaStream_t);
}
namespace infini::ops {
template <>
class Operator<PerChannelQuantI8, Device::Type::kNvidia, 0>
    : public CudaPerChannelQuantI8<Runtime<Device::Type::kNvidia>> {
 public:
  using Base = CudaPerChannelQuantI8<Runtime<Device::Type::kNvidia>>;
  using Base::Base;

  static bool supports(const Tensor x, Tensor packed, Tensor scale) {
    if (!Base::supports(x, packed, scale)) return false;
    const int device = x.device().index();
    if (x.dtype() == DataType::kBFloat16) {
      int major = 0;
      if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                 device) != cudaSuccess ||
          major < 8)
        return false;
    }
    return true;
  }

  void operator()(const Tensor x, Tensor packed, Tensor scale) const override {
    if (!supports(x, packed, scale))
      throw std::invalid_argument("unsupported per-channel INT8 operands");
    nvidia_per_channel_i8_detail::Launch(
        x.data(), static_cast<std::int8_t*>(packed.data()),
        static_cast<float*>(scale.data()), x.dtype(), x.shape()[0],
        x.shape()[1], static_cast<cudaStream_t>(stream_ ? stream_ : 0));
  }
};
}  // namespace infini::ops
