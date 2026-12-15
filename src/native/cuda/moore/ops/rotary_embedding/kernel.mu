#include "kernel.cuh"

namespace infini::ops::moore_rotary_embedding_detail {

__global__ void RotatePacks(Pack* query, const Pack* cos_sin,
                            const int64_t* positions, ptrdiff_t token_stride,
                            ptrdiff_t head_stride, ptrdiff_t cache_stride,
                            size_t num_heads, bool inverse) {
  const auto token = blockIdx.x;
  const auto head = blockIdx.y * blockDim.y + threadIdx.y;
  if (head >= num_heads) return;
  const auto half = blockDim.x;
  auto* row = query + token * token_stride + head * head_stride + threadIdx.x;
  const auto* cache = cos_sin + positions[token] * cache_stride + threadIdx.x;
  const Pack cosine = cache[0], sine = cache[half];
  Pack lo = row[0], hi = row[half];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x = __bfloat162float(lo.values[i]);
    const float y = __bfloat162float(hi.values[i]);
    const float cs = __bfloat162float(cosine.values[i]);
    const float sn = __bfloat162float(sine.values[i]);
    const float s = inverse ? -sn : sn;
    lo.values[i] = __float2bfloat16_rn(x * cs - y * s);
    hi.values[i] = __float2bfloat16_rn(y * cs + x * s);
  }
  row[0] = lo;
  row[half] = hi;
}

}  // namespace infini::ops::moore_rotary_embedding_detail
