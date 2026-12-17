#ifndef INFINI_OPS_CUDA_NSA_SELECTED_ATTENTION_KERNEL_CUH_
#define INFINI_OPS_CUDA_NSA_SELECTED_ATTENTION_KERNEL_CUH_
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace infini::ops {
template <typename Backend, typename BFloat16>
__global__ void NsaSelectedAttentionKernel(
    const BFloat16* __restrict__ q, const BFloat16* __restrict__ k,
    const BFloat16* __restrict__ v, const int32_t* __restrict__ indices,
    float* __restrict__ out, size_t batch, size_t q_len, size_t heads,
    size_t dim, size_t kv_len, size_t groups, size_t slots,
    size_t block_size, float scale) {
  constexpr int D = 128;
  __shared__ float reduction[4];
  const size_t linear = blockIdx.x;
  const size_t h = linear % heads;
  const size_t m = (linear / heads) % q_len;
  const size_t b = linear / (heads * q_len);
  if (b >= batch) return;
  const size_t ratio = heads / groups;
  const size_t g = h / ratio;
  const int d = threadIdx.x;
  const int warp = d >> 5;
  const int lane = d & 31;
  const size_t qbase = ((b * q_len + m) * heads + h) * dim;
  const size_t index_base = ((b * q_len + m) * groups + g) * slots;
  float max_score = -INFINITY;
  float norm = 0.0f;
  float accum = 0.0f;
  const float qd = __bfloat162float(q[qbase + d]);

  for (size_t s = 0; s < slots; ++s) {
    const int32_t block_id = indices[index_base + s];
    if (block_id < 0) continue;
    const size_t start = static_cast<size_t>(block_id) * block_size;
    for (size_t t = 0; t < block_size; ++t) {
      const size_t pos = start + t;
      if (pos >= kv_len || pos > m) continue;
      const size_t kvbase = ((b * kv_len + pos) * groups + g) * dim;
      const float kd = __bfloat162float(k[kvbase + d]);
      float partial = qd * kd;
      for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset, 32);
      if (lane == 0) reduction[warp] = partial;
      __syncthreads();
      if (warp == 0) {
        float total = lane < 4 ? reduction[lane] : 0.0f;
        total += __shfl_down_sync(0xffffffff, total, 2, 32);
        total += __shfl_down_sync(0xffffffff, total, 1, 32);
        if (lane == 0) reduction[0] = total;
      }
      __syncthreads();
      const float score = reduction[0] * scale;
      const float next_max = fmaxf(max_score, score);
      const float old_scale = isinf(max_score) ? 0.0f : expf(max_score - next_max);
      const float new_scale = expf(score - next_max);
      const float vd = __bfloat162float(v[kvbase + d]);
      accum = accum * old_scale + new_scale * vd;
      norm = norm * old_scale + new_scale;
      max_score = next_max;
      __syncthreads();
    }
  }
  const size_t obase = ((b * q_len + m) * heads + h) * (dim + 1);
  out[obase + d] = norm > 0.0f ? accum / norm : 0.0f;
  if (d == 0) out[obase + dim] = norm > 0.0f ? max_score + logf(norm) : -INFINITY;
}
}  // namespace infini::ops
#endif
