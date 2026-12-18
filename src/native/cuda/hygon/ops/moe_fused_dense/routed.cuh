#pragma once
#include "native/cuda/hygon/caster.cuh"

namespace infini::ops::hygon_moe {
// Each subgroup shares one input across a gate/up pair or two adjacent
// down-projection rows. A missing final partner aliases the first row.
template <typename T, bool Gate>
__global__ void RouteMatvec(const T* input, const T* weights, const T* bias,
                            const int* map, int divisor, int inner,
                            int channels, T* output, bool round_projection) {
  using C = Caster<Device::Type::kHygon>;
  constexpr int width = 32;
  const int p = blockIdx.y, lane = threadIdx.x % width;
  const int c =
      ((blockIdx.x * blockDim.x + threadIdx.x) / width) * (Gate ? 1 : 2);
  if (c >= channels) return;
  const int delta = Gate ? channels : int(c + 1 < channels);
  float a = 0.f, b = 0.f;
  if (map[p] >= 0) {
    const size_t row = size_t(map[p]) * channels * (Gate ? 2 : 1) + c;
    const T* w = weights + row * inner;
    const T* x = input + size_t(p / divisor) * inner;
    // Issue independent reads for several stripes together. Keep each lane's
    // FMA chain and the final reduction order unchanged.
    constexpr int stripes = Gate ? 8 : 6;
    int j = lane;
    for (; j + (stripes - 1) * width < inner; j += stripes * width) {
#pragma unroll
      for (int i = 0; i < stripes; ++i) {
        const int col = j + i * width;
        const float v = C::Cast<float>(x[col]);
        a = fmaf(v, C::Cast<float>(w[col]), a);
        b = fmaf(v, C::Cast<float>(w[size_t(delta) * inner + col]), b);
      }
    }
    for (; j < inner; j += width) {
      float v = C::Cast<float>(x[j]);
      a = fmaf(v, C::Cast<float>(w[j]), a);
      b = fmaf(v, C::Cast<float>(w[size_t(delta) * inner + j]), b);
    }
    for (int off = width / 2; off; off /= 2) {
      a += __shfl_down(a, off, width);
      b += __shfl_down(b, off, width);
    }
    if (lane == 0) {
      if (round_projection) {
        a = C::Cast<float>(C::Cast<T>(a));
        b = C::Cast<float>(C::Cast<T>(b));
      }
      if (bias) {
        a = C::Cast<float>(C::Cast<T>(a + C::Cast<float>(bias[row])));
        b = C::Cast<float>(C::Cast<T>(b + C::Cast<float>(bias[row + delta])));
      }
      if constexpr (Gate) a = (a / (1.f + expf(-a))) * b;
    }
  }
  if (lane == 0) {
    const size_t pos = size_t(p) * channels + c;
    output[pos] = C::Cast<T>(a);
    if (!Gate && delta) output[pos + 1] = C::Cast<T>(b);
  }
}
static __global__ void MapRoutes(const int* sorted, const int* experts,
                                 const int* total, int capacity, int nblocks,
                                 int tile, int pairs, int e,
                                 int* route_expert) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= capacity || row >= *total || row / tile >= nblocks) return;
  const int p = sorted[row], expert = experts[row / tile];
  if (p >= 0 && p < pairs && expert >= 0 && expert < e)
    route_expert[p] = expert;
}
// The BLAS batch has a fixed capacity. Invalid/padding tiles reference expert
// zero, but their rows are never included in the final token reduction.
template <typename T>
__global__ void Prepare(const T* x, const T* w13, const T* w2,
                        const int* sorted, const int* experts, const int* total,
                        int pairs, int k, int h, int d, int e, int tile,
                        int sorted_capacity, int expert_capacity, int* inverse,
                        T* packed, T* gate, T* act, T* down, void** ptrs,
                        int blocks) {
  const int row = blockIdx.x, b = row / tile;
  const int expert = row < *total && b < expert_capacity ? experts[b] : -1;
  const int pair =
      expert >= 0 && expert < e && row < sorted_capacity ? sorted[row] : -1;
  if (threadIdx.x == 0) {
    if (pair >= 0 && pair < pairs) inverse[pair] = row;
    if (row % tile == 0) {
      const size_t ix = expert >= 0 && expert < e ? expert : 0;
      ptrs[b] = const_cast<T*>(w13 + ix * (2 * d) * h);
      ptrs[blocks + b] = packed + size_t(row) * h;
      ptrs[2 * blocks + b] = gate + size_t(row) * (2 * d);
      ptrs[3 * blocks + b] = const_cast<T*>(w2 + ix * h * d);
      ptrs[4 * blocks + b] = act + size_t(row) * d;
      ptrs[5 * blocks + b] = down + size_t(row) * h;
    }
  }
  for (int j = threadIdx.x; j < h; j += blockDim.x)
    packed[size_t(row) * h + j] =
        pair >= 0 && pair < pairs ? x[size_t(pair / k) * h + j]
                                  : Caster<Device::Type::kHygon>::Cast<T>(0.f);
}
template <typename T>
__global__ void Activate(const T* gate, const T* bias, T* act, int d, int tile,
                         const int* experts, const int* total, int count,
                         int e) {
  const int row = blockIdx.x;
  const int b = row / tile;
  const int ix = bias && row < *total && b < count ? experts[b] : -1;
  using C = Caster<Device::Type::kHygon>;
  for (int j = threadIdx.x; j < d; j += blockDim.x) {
    const size_t start = size_t(row) * 2 * d + j;
    float g = C::Cast<float>(gate[start]), u = C::Cast<float>(gate[start + d]);
    if (bias && ix >= 0 && ix < e) {
      g = C::Cast<float>(
          C::Cast<T>(g + C::Cast<float>(bias[size_t(ix) * 2 * d + j])));
      u = C::Cast<float>(
          C::Cast<T>(u + C::Cast<float>(bias[size_t(ix) * 2 * d + d + j])));
    }
    act[size_t(row) * d + j] = C::Cast<T>((g / (1.f + expf(-g))) * u);
  }
}
template <typename T>
__global__ void Combine(T* out, const T* down, const T* bias,
                        const float* weights, const int* inverse,
                        const int* experts, int k, int h, int tile) {
  using C = Caster<Device::Type::kHygon>;
  const int t = blockIdx.x;
  // Split wide rows across blocks without reordering the expert sum.
  for (size_t j = blockIdx.y * blockDim.x + threadIdx.x; j < size_t(h);
       j += gridDim.y * blockDim.x) {
    float sum = 0;
    for (int i = 0; i < k; ++i) {
      const int pair = t * k + i, row = inverse ? inverse[pair] : pair;
      if (row < 0) continue;
      float v = C::Cast<float>(down[size_t(row) * h + j]);
      if (bias)
        v = C::Cast<float>(C::Cast<T>(
            v + C::Cast<float>(bias[size_t(experts[row / tile]) * h + j])));
      sum += v * weights[pair];
    }
    out[size_t(t) * h + j] = C::Cast<T>(sum);
  }
}
}  // namespace infini::ops::hygon_moe
