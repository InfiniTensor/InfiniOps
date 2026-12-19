#include "kernel.cuh"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/ops/rotary_embedding/kernel.cuh"

namespace infini::ops::moore_rotary_embedding_detail {

__global__ void RotateInterleaved(const int64_t* positions, const float* cache,
                                  int64_t cache_stride, int64_t query_stride,
                                  int64_t key_stride, int64_t query_head_stride,
                                  int64_t key_head_stride, size_t heads,
                                  size_t kv_heads, bool inverse,
                                  __mt_bfloat16* query, __mt_bfloat16* key) {
  const size_t token = blockIdx.x;
  cache += positions[token] * cache_stride;
  for (size_t head = threadIdx.y; head < heads; head += blockDim.y) {
    auto* row = query + token * query_stride + head * query_head_stride;
    ApplyRotaryPair<Device::Type::kMoore, __mt_bfloat16, float, false>(
        row, cache, threadIdx.x, blockDim.x, inverse);
  }
  for (size_t head = threadIdx.y; head < kv_heads; head += blockDim.y) {
    auto* row = key + token * key_stride + head * key_head_stride;
    ApplyRotaryPair<Device::Type::kMoore, __mt_bfloat16, float, false>(
        row, cache, threadIdx.x, blockDim.x, inverse);
  }
}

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
