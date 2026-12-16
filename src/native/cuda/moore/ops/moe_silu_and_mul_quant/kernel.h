#ifndef INFINI_OPS_MOORE_MOE_SILU_AND_MUL_QUANT_KERNEL_H_
#define INFINI_OPS_MOORE_MOE_SILU_AND_MUL_QUANT_KERNEL_H_

#include "base/moe_silu_and_mul_quant.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<MoeSiluAndMulQuant, Device::Type::kMoore>
    : public MoeSiluAndMulQuant {
 public:
  bool capture_safe() const override { return true; }

  using MoeSiluAndMulQuant::MoeSiluAndMulQuant;

  void operator()(const Tensor input, const Tensor weights, const Tensor sorted,
                  const Tensor total, const int64_t num_routes,
                  const float limit, Tensor out, Tensor scale) const override {
    if (!input.size(0)) return;
    moore_moe_silu_and_mul_quant_detail::
        Quantize<<<dim3((input.size(0) + 7) / 8, out.size(1) / 128), 256, 0,
                   static_cast<musaStream_t>(stream_)>>>(
            static_cast<const __mt_bfloat16*>(input.data()),
            static_cast<const float*>(weights.data()),
            static_cast<const int32_t*>(sorted.data()),
            static_cast<const int32_t*>(total.data()), num_routes,
            input.size(0), out.size(1), limit,
            static_cast<uint8_t*>(out.data()),
            static_cast<float*>(scale.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};

}  // namespace infini::ops

#endif
