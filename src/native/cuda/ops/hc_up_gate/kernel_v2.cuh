#pragma once

namespace infini::ops::hc_decode {

// A warp owns a channel across all groups and both decode rows. The
// activation may have a non-vector-aligned stride in the packed projection.
template <typename B, int Rows, int Warps>
__global__ void tile(const B* down, const B* weight, const B* normed,
                     const B* logits, B* mixed, B* inject, int width,
                     size_t down_stride, size_t logit_stride) {
  int tid = threadIdx.x, lane = tid % 32, j = blockIdx.x * Warps + tid / 32;
  uint4 w[4];
  for (int g = 0; g < 4; ++g)
    w[g] = reinterpret_cast<const uint4*>(weight + (g * width + j) * 256)[lane];
  float vals[Rows] = {};
  for (int r = 0; r < Rows; ++r)
    if (lane < 4) vals[r] = normed[(r * 4 + lane) * width + j];
  __shared__ __align__(16) B act[Rows][256];
  for (int r = 0; r < Rows; ++r) {
    for (int t = tid; t < 256; t += Warps * 32) {
      float x = down[r * down_stride + t];
      act[r][t] = B(__fmul_rn(x, __frcp_rn(__fadd_rn(1.f, __expf(-x)))));
    }
    if (blockIdx.x == 0 && tid < 4)
      inject[r * 4 + tid] =
          B(2.f / (1.f + expf(-float(logits[r * logit_stride + tid]))));
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    uint4 a = reinterpret_cast<const uint4*>(act[r])[lane];
    float dots[4] = {};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      for (int i = 0; i < 8; ++i)
        dots[g] = fmaf(float(reinterpret_cast<B*>(&a)[i]),
                       float(reinterpret_cast<B*>(&w[g])[i]), dots[g]);
    }
    for (int d = 16; d; d >>= 1)
      for (float& s : dots) s += __shfl_xor_sync(0xffffffff, s, d);
    // Each of lanes 0..3 evaluates one group. Broadcast in group order
    // to preserve the original BF16 gate rounding and FP32 accumulation.
    float dot = lane == 0   ? dots[0]
                : lane == 1 ? dots[1]
                : lane == 2 ? dots[2]
                            : dots[3];
    float value = lane < 4 ? float(B(1.f / (1.f + expf(-dot)))) : 0.f;
    float result = 0;
    for (int g = 0; g < 4; ++g)
      result += __shfl_sync(0xffffffff, value, g) *
                __shfl_sync(0xffffffff, vals[r], g);
    if (!lane) mixed[r * width + j] = B(result * .25f);
  }
}

}  // namespace infini::ops::hc_decode
