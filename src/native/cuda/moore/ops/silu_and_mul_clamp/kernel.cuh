#ifndef INFINI_OPS_MOORE_SILU_AND_MUL_CLAMP_KERNEL_CUH_
#define INFINI_OPS_MOORE_SILU_AND_MUL_CLAMP_KERNEL_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <type_traits>

namespace infini::ops {

namespace moore_silu_and_mul_clamp_detail {
template <typename T>
__global__ void Activate(const __mt_bfloat16* input, float limit, T* out,
                         size_t elements, size_t hidden) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  const size_t offset = (i / hidden) * 2 * hidden + i % hidden;
  float gate = __bfloat162float(input[offset]);
  float up = __bfloat162float(input[offset + hidden]);
  gate = gate > limit ? limit : gate;
  up = up < -limit ? -limit : (up > limit ? limit : up);
  const float value = (gate / (1.0f + expf(-gate))) * up;
  if constexpr (std::is_same_v<T, float>)
    out[i] = value;
  else
    out[i] = __float2bfloat16_rn(value);
}
}  // namespace moore_silu_and_mul_clamp_detail

}  // namespace infini::ops

#endif
