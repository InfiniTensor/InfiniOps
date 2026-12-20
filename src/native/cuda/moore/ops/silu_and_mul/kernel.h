#ifndef INFINI_OPS_MOORE_SILU_AND_MUL_KERNEL_H_
#define INFINI_OPS_MOORE_SILU_AND_MUL_KERNEL_H_

#include <utility>

// clang-format off
#include "native/cuda/moore/polyfills.cuh"
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/silu_and_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kMoore>
    : public CudaSiluAndMul<Runtime<Device::Type::kMoore>> {
 public:
  bool capture_safe() const override { return true; }
  using Base = CudaSiluAndMul<Runtime<Device::Type::kMoore>>;
  using Base::Base;
  void operator()(const Tensor input, Tensor out) const override {
    using Pack = detail::SiluBf16Pack<__mt_bfloat16>;
    if (out_type_ == DataType::kBFloat16 && is_input_contiguous_ &&
        is_out_contiguous_ && hidden_size_ == 192 && output_size_ > 0 &&
        output_size_ / 192 <= 65535 &&
        (reinterpret_cast<uintptr_t>(input.data()) |
         reinterpret_cast<uintptr_t>(out.data())) %
                alignof(Pack) ==
            0) {
      // One warp covers all 24 BF16 vectors of a TP8 Qwen expert row.
      detail::SiluAndMulPackedBf16<Device::Type::kMoore, __mt_bfloat16, 32>
          <<<dim3(1, output_size_ / 192), 32, 0,
             static_cast<musaStream_t>(stream_)>>>(
              static_cast<const Pack*>(input.data()),
              static_cast<Pack*>(out.data()), 24);
      const auto status = musaGetLastError();
      if (status != musaSuccess)
        throw std::runtime_error(musaGetErrorString(status));
      return;
    }
    Base::operator()(input, out);
  }
};

}  // namespace infini::ops

#endif
