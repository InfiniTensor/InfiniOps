#ifndef INFINI_OPS_MOORE_DECODE_E8M0_KERNEL_H_
#define INFINI_OPS_MOORE_DECODE_E8M0_KERNEL_H_

#include "base/decode_e8m0.h"
#include "native/cuda/moore/low_precision.cuh"

namespace infini::ops {
namespace moore_e8m0_detail {
__global__ void Decode(const uint8_t* input, float* out, size_t count) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = moore_low_precision::DecodeE8m0(input[i]);
}
}  // namespace moore_e8m0_detail
template <>
class Operator<DecodeE8m0, Device::Type::kMoore> : public DecodeE8m0 {
 public:
  using DecodeE8m0::DecodeE8m0;
  void operator()(const Tensor input, Tensor out) const override {
    CheckAlias(input, out);
    if (!input.numel()) return;
    moore_e8m0_detail::Decode<<<(input.numel() + 255) / 256, 256, 0,
                                static_cast<musaStream_t>(stream_)>>>(
        static_cast<const uint8_t*>(input.data()),
        static_cast<float*>(out.data()), input.numel());
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore DecodeE8m0 launch failed");
  }
};
}  // namespace infini::ops
#endif
