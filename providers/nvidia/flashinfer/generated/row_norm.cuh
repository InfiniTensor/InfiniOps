#pragma once

// A single grid can cover independent row sets. The weight period describes
// the number of distinct scale vectors per input row. Each block owns its
// complete reduction and both optional output streams, with no global scratch.
#include <flashinfer/math.cuh>

namespace infini::ops::fi {

template <class T> struct NormRows {
  const T *input, *weight;
  T *out;
  unsigned rows, width, period;
  const T *residual = nullptr;
  T *sum = nullptr;
};

template <class T>
NormRows<T> norm_rows(const Tensor &x, const Tensor &weight, const Tensor &out,
                      unsigned width, unsigned period = 1) {
  return {ptr<T>(x), ptr<T>(weight), ptr<T>(out), unsigned(x.numel() / width), width, period};
}

__device__ inline float warp_sum(float x) {
#pragma unroll
  for (int mask = 16; mask; mask >>= 1)
    x += flashinfer::math::shfl_xor_sync(x, mask);
  return x;
}

template <class T, unsigned Threads>
__global__ void norm_grid(NormRows<T> a, NormRows<T> b, float eps) {
  const bool second = blockIdx.x >= a.rows;
  const auto r = second ? b : a;
  const unsigned row = second ? blockIdx.x - a.rows : blockIdx.x;
  const unsigned begin = row * r.width;
  const T *weight = r.weight + (r.period == 1 ? 0 : row % r.period * r.width);
  const auto tid = threadIdx.x;
  const auto load = [&](unsigned i) {
    const float x = float(r.input[begin + i]);
    return r.residual ? x + float(r.residual[begin + i]) : x;
  };
  float sq = 0.f;
  for (unsigned i = tid; i < r.width; i += Threads) {
    const float x = load(i);
    sq = fmaf(x, x, sq);
  }
  sq = warp_sum(sq);
  if constexpr (Threads > 32) {
    __shared__ float sums[Threads / 32];
    if ((tid & 31) == 0)
      sums[tid / 32] = sq;
    __syncthreads();
    const unsigned lane = tid & 31;
    sq = warp_sum(lane < Threads / 32 ? sums[lane] : 0.f);
  }
  const float scale = flashinfer::math::rsqrt(sq / float(r.width) + eps);
  for (unsigned i = tid; i < r.width; i += Threads) {
    const float x = load(i);
    if (r.sum)
      r.sum[begin + i] = T(x);
    r.out[begin + i] = T(x * scale * float(weight[i]));
  }
}

template <class T>
void normalize(cudaStream_t stream, float eps, NormRows<T> a, NormRows<T> b = {}) {
  // Bridge validates signed 32-bit element counts and nonempty rows.
  const unsigned blocks = a.rows + b.rows;
  if (a.width <= 128 && b.width <= 128)
    norm_grid<T, 32><<<blocks, 32, 0, stream>>>(a, b, eps);
  else
    norm_grid<T, 256><<<blocks, 256, 0, stream>>>(a, b, eps);
  check(cudaGetLastError());
}
} // namespace infini::ops::fi
