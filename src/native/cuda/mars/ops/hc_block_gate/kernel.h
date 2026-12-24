#ifndef INFINI_OPS_MARS_HC_BLOCK_GATE_KERNEL_H_
#define INFINI_OPS_MARS_HC_BLOCK_GATE_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/hc_block_gate/kernel.h"

namespace infini::ops {

namespace mars_hc {
using Bf = __hpcc_bfloat16;
static __global__ void Mix(Bf* out, Bf* inject, const Bf* up, const Bf* norm,
                           const Bf* logits, size_t stride) {
  const size_t row = blockIdx.x;
  if (threadIdx.x < 4) {
    const float x = __bfloat162float(logits[row * stride + threadIdx.x]);
    inject[row * 4 + threadIdx.x] = __float2bfloat16(2.f / (1.f + expf(-x)));
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = j * 256 + threadIdx.x;
    float total = 0.f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const size_t i = (row * 4 + g) * 2048 + col;
      const float x = __bfloat162float(up[i]);
      const Bf gate = __float2bfloat16(1.f / (1.f + expf(-x)));
      total += __bfloat162float(gate) * __bfloat162float(norm[i]);
    }
    out[row * 2048 + col] = __float2bfloat16(total * .25f);
  }
}
}  // namespace mars_hc

template <>
class Operator<HcBlockGate, Device::Type::kMars>
    : public CudaHcBlockGate<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaHcBlockGate<Runtime<Device::Type::kMars>>::CudaHcBlockGate;

  void operator()(const Tensor up, const Tensor normed,
                  const Tensor logits, size_t hidden, size_t groups,
                  Tensor mixed, Tensor inject) const override {
    using Base = CudaHcBlockGate<Runtime<Device::Type::kMars>>;
    using mars_hc::Bf;
    if (hidden != 2048 || groups != 4 || rows_ < 128 ||
        dtype_ != DataType::kBFloat16)
      return Base::operator()(up, normed, logits, hidden, groups, mixed, inject);
    auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(stream_);
    mars_hc::Mix<<<rows_, 256, 0, stream>>>(
        static_cast<Bf*>(mixed.data()), static_cast<Bf*>(inject.data()),
        static_cast<const Bf*>(up.data()), static_cast<const Bf*>(normed.data()),
        static_cast<const Bf*>(logits.data()), inject_row_stride_);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_HC_BLOCK_GATE_KERNEL_H_
