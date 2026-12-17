#ifndef INFINI_OPS_MOORE_SILU_AND_MUL_CLAMP_KERNEL_H_
#define INFINI_OPS_MOORE_SILU_AND_MUL_CLAMP_KERNEL_H_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include "base/silu_and_mul_clamp.h"
#include "kernel.cuh"
#include "native/cuda/moore/data_type_.h"

namespace infini::ops {

template <>
class Operator<SiluAndMulClamp, Device::Type::kMoore> : public SiluAndMulClamp {
 public:
  bool capture_safe() const override { return true; }
  using SiluAndMulClamp::SiluAndMulClamp;
  void operator()(const Tensor input, const float limit,
                  Tensor out) const override {
    if (!out.numel()) return;
    DispatchFunc<List<DataType::kBFloat16, DataType::kFloat32>>(
        out.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          moore_silu_and_mul_clamp_detail::
              Activate<<<(out.numel() + 255) / 256, 256, 0,
                         static_cast<musaStream_t>(stream_)>>>(
                  static_cast<const __mt_bfloat16*>(input.data()), limit,
                  static_cast<T*>(out.data()), out.numel(), out.size(-1));
        },
        "Moore SiluAndMulClamp");
    assert(musaGetLastError() == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
