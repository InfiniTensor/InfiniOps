#include "kernel.cuh"
#include "native/cuda/moore/ops/rotary_embedding_quant/kernel.cuh"

namespace infini::ops::moore_fp8_mqa_query_detail {

__global__ void Prepare(const __mt_bfloat16* input, const int64_t* positions,
                        const float* cache, const float* projection,
                        const float* factors, size_t count, size_t heads,
                        size_t rot_dim, size_t stride, uint8_t* query,
                        float* weights) {
  const size_t head = blockIdx.z * 4 + threadIdx.x / 32;
  if (head >= heads) return;
  const size_t row = (blockIdx.y * gridDim.x + blockIdx.x) * heads + head;
  auto* out = query + row * 128;
  const int lane = threadIdx.x % 32;
  if (blockIdx.x >= count) {
    for (int i = lane; i < 128; i += 32) out[i] = 0;
    if (!lane) weights[row] = 0;
    return;
  }
  const size_t token = blockIdx.y * count + blockIdx.x;
  const float scale = moore_rotary_quant_detail::RotaryBlock<128, true>(
      input + (token * heads + head) * 128, cache + positions[token] * rot_dim,
      rot_dim, 128 - rot_dim, 0, false, false, out);
  if (!lane) {
    const auto value = __float2bfloat16_rn(projection[token * stride + head]);
    weights[row] = __bfloat162float(value) * scale * factors[0] * factors[1];
  }
}

}  // namespace infini::ops::moore_fp8_mqa_query_detail
