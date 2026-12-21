// Butterfly adapted from InfiniCore f16d6bb0fcc244cc4b393004551c318f62331d79,
// ops/deepseek_v4_fused_q_indexer_rope_hadamard_quant/*_kernel.cu.
// MIT: LICENSES/InfiniCore-MIT.txt. RoPE and QDQ use their existing Ops.
#ifndef INFINI_OPS_MOORE_HADAMARD_KERNEL_H_
#define INFINI_OPS_MOORE_HADAMARD_KERNEL_H_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include "base/hadamard.h"

namespace infini::ops {
namespace moore_hadamard_detail {
__global__ void Transform(const __mt_bfloat16* input, __mt_bfloat16* out) {
  const int lane = threadIdx.x;
  const size_t row = static_cast<size_t>(blockIdx.x) * 128;
  __shared__ float values[128];
  values[lane] = __bfloat162float(input[row + lane]);
  __syncthreads();
  for (int span = 1; span < 128; span <<= 1) {
    const int offset = lane & (2 * span - 1);
    if (offset < span) {
      const float a = values[lane], b = values[lane + span];
      values[lane] = a + b;
      values[lane + span] = a - b;
    }
    __syncthreads();
  }
  out[row + lane] = __float2bfloat16_rn(values[lane] * 0.08838834764831845f);
}
}  // namespace moore_hadamard_detail

template <>
class Operator<Hadamard, Device::Type::kMoore> : public Hadamard {
 public:
  Operator(const Tensor input, Tensor out) : Hadamard(input, out) {
    if (input.dtype() != DataType::kBFloat16 || input.size(-1) != 128 ||
        !input.IsContiguous() || !out.IsContiguous())
      throw std::invalid_argument(
          "Moore Hadamard requires contiguous BF16 dim=128");
  }
  void operator()(const Tensor input, Tensor out) const override {
    if (!input.numel()) return;
    moore_hadamard_detail::Transform<<<input.numel() / 128, 128, 0,
                                       static_cast<musaStream_t>(stream_)>>>(
        static_cast<const __mt_bfloat16*>(input.data()),
        static_cast<__mt_bfloat16*>(out.data()));
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore Hadamard launch failed");
  }
};
}  // namespace infini::ops
#endif
