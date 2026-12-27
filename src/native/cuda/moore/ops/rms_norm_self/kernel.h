// Row reduction adapted from InfiniCore
// f16d6bb0fcc244cc4b393004551c318f62331d79,
// deepseek_v4_rmsnorm_self_kernel.cu. BF16 intermediates follow the official
// DeepSeek-V4 Attention.forward Q norm; learned RmsNorm is unchanged.
#ifndef INFINI_OPS_MOORE_RMS_NORM_SELF_KERNEL_H_
#define INFINI_OPS_MOORE_RMS_NORM_SELF_KERNEL_H_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include "base/rms_norm_self.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<RmsNormSelf, Device::Type::kMoore> : public RmsNormSelf {
 public:
  bool capture_safe() const override { return true; }
  using RmsNormSelf::RmsNormSelf;
  void operator()(const Tensor input, const float eps,
                  Tensor out) const override {
    if (!input.numel()) return;
    const auto begin = reinterpret_cast<uintptr_t>(out.data());
    const auto other = reinterpret_cast<uintptr_t>(input.data());
    const auto bytes = input.numel() * 2;
    if (begin != other && begin < other + bytes && other < begin + bytes)
      throw std::invalid_argument("RmsNormSelf rejects partial overlap");
    const auto rows = input.numel() / input.size(-1);
    if (input.size(-1) == 512 && rows >= 512) {
      moore_rms_norm_self_detail::WarpNormalize<<<
          (rows + 7) / 8, 256, 0, static_cast<musaStream_t>(stream_)>>>(
          static_cast<const __mt_bfloat16*>(input.data()),
          static_cast<__mt_bfloat16*>(out.data()), rows, input.size(-1), eps);
    } else {
      moore_rms_norm_self_detail::
          Normalize<<<rows, 256, 0, static_cast<musaStream_t>(stream_)>>>(
              static_cast<const __mt_bfloat16*>(input.data()),
              static_cast<__mt_bfloat16*>(out.data()), input.size(-1), eps);
    }
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore RmsNormSelf launch failed.");
  }
};
}  // namespace infini::ops
#endif
