#pragma once
#include "head.h"
#include "bfloat16.h"
#include <cmath>
#include <cfloat>

namespace infini::ops::aten_ops::gpu {
namespace head_detail {
constexpr int threads = 256;
template<bool Max>
__device__ float combine(float a, float b) { return Max ? fmaxf(a, b) : a + b; }

template<bool Max, int N = threads>
__device__ float reduce(float x) {
  __shared__ float partial[N];
  partial[threadIdx.x] = x;
  __syncthreads();
#pragma unroll
  for (int half_block = N / 2; half_block; half_block /= 2) {
    if (threadIdx.x < half_block)
      partial[threadIdx.x] = combine<Max>(partial[threadIdx.x], partial[threadIdx.x + half_block]);
    __syncthreads();
  }
  float result = partial[0];
  __syncthreads();
  return result;
}

__global__ void dot(const Bits *x, const Bits *w, const int64_t *ids,
                    float *scores, int width, int64_t pitch) {
  const Bits *row = w + ids[blockIdx.x] * pitch;
  float total = 0;
  for (int j = threadIdx.x; j < width; j += threads)
    total += widen(x[j]) * widen(row[j]);
  total = reduce<false>(total);
  if (!threadIdx.x) scores[blockIdx.x] = widen(narrow(total));
}

__global__ void outer(const Bits *x, const Bits *w, const int64_t *ids, const float *dscores,
                      Bits *dx, Bits *dw, int width, int k, int64_t pitch) {
  int j = blockIdx.x * threads + threadIdx.x;
  if (j >= width) return;
  float total = 0;
  for (int i = 0; i < k; ++i) {
    float g = widen(narrow(dscores[i]));
    total += g * widen(w[ids[i] * pitch + j]);
    if (dw) dw[i * width + j] = narrow(g * widen(x[j]));
  }
  dx[j] = narrow(total);
}

// Each tile writes only two floats, even when logits are read-only FP32.
// Merge the partial sums relative to the final maximum in a second launch.
__device__ float read(const Bits *p, int i) { return widen(p[i]); }
__device__ float read(const float *p, int i) { return p[i]; }
__device__ void write(Bits *p, float x) { *p = narrow(x); }
__device__ void write(float *p, float x) { *p = x; }

template<class T>
__global__ void partials(const T *z, int width, int64_t pitch, float *scratch) {
  z += blockIdx.y * pitch;
  constexpr int n = ce_block / threads;
  float data[n], largest = -INFINITY, sum = 0;
  const int start = blockIdx.x * ce_block + threadIdx.x;
#pragma unroll
  for (int i = 0; i < n; ++i) {
    int j = start + i * threads;
    data[i] = j < width ? read(z, j) : -INFINITY;
    largest = fmaxf(largest, data[i]);
  }
  largest = reduce<true>(largest);
#pragma unroll
  for (int i = 0; i < n; ++i)
    sum += expf(data[i] - largest);
  sum = reduce<false>(sum);
  if (!threadIdx.x) {
    int index = 2 * (blockIdx.y * gridDim.x + blockIdx.x);
    scratch[index] = largest;
    scratch[index + 1] = largest == -INFINITY ? 0.f : sum;
  }
}

template<class T>
__global__ void finish(const T *z, int width, int64_t pitch, const int64_t *target,
                       float *maximum, float *inverse, float *loss, const float *scratch, int tiles) {
  int row = blockIdx.x, i = threadIdx.x;
  scratch += 2 * row * tiles;
  float local = i < tiles ? scratch[2 * i] : -INFINITY;
  float m = reduce<true>(local);
  float value = i < tiles ? expf(local - m) * scratch[2 * i + 1] : 0.f;
  float sum = reduce<false>(value);
  if (!i) {
    const int64_t id = target[row];
    maximum[row] = m;
    inverse[row] = 1.f / sum;
    loss[row] = id < 0 || id >= width ? NAN : (m - read(z + row * pitch, int(id))) + logf(sum);
  }
}

template<class T>
__global__ void gradient(const T *z, int width, int64_t pitch, const int64_t *target,
                         const float *maximum, const float *inverse, const float *dy,
                         T *out, int64_t start, int64_t vocab) {
  int j = blockIdx.x * threads + threadIdx.x;
  if (j >= width) return;
  int row = blockIdx.y;
  int64_t id = target[row];
  float p = expf(read(z + row * pitch, j) - maximum[row]) * inverse[row];
  float g = id < 0 || id >= vocab ? NAN : (p - float(j + start == id)) * dy[row];
  write(out + int64_t(row) * width + j, g);
}

// One CTA owns the step and all updates of one small shard. No inter-CTA
// fence or host read of the counters is needed, even for zero gradients.
__global__ void update(AdamBatch batch, float lr, float decay, float a, float b,
                       float beta1, float beta2, float log1, float log2, float eps) {
  const auto s = batch.shards[blockIdx.x];
  __shared__ float rate, denom;
  if (!threadIdx.x) {
    int64_t t = *s.step + 1;
    *s.step = t;
    rate = lr / -expm1f(float(t) * log1);
    denom = sqrtf(-expm1f(float(t) * log2));
  }
  __syncthreads();
  for (int j = threadIdx.x; j < s.n; j += threads) {
    float g = widen(static_cast<const Bits *>(s.grad)[j]);
    float m = beta1 * s.m[j] + a * g;
    float v = beta2 * s.v[j] + b * (g * g);
    float value = decay * s.master[j] - (rate * m) / (sqrtf(v) / denom + eps);
    s.m[j] = m;
    s.v[j] = v;
    s.master[j] = value;
    static_cast<Bits *>(s.param)[j] = narrow(value);
  }
}
} // namespace head_detail

void candidates(const void *x, const void *w, const int64_t *ids, float *scores,
                int width, int k, int64_t pitch) {
  head_detail::dot<<<k, head_detail::threads, 0, GPU_STREAM()>>>(
      static_cast<const Bits *>(x), static_cast<const Bits *>(w), ids, scores, width, pitch);
  GPU_CHECK();
}

void candidates_backward(const void *x, const void *w, const int64_t *ids, const float *dscores,
                         void *dx, void *dw, int width, int k, int64_t pitch) {
  constexpr int n = head_detail::threads;
  head_detail::outer<<<(width + n - 1) / n, n, 0, GPU_STREAM()>>>(
      static_cast<const Bits *>(x), static_cast<const Bits *>(w), ids, dscores,
      static_cast<Bits *>(dx), static_cast<Bits *>(dw), width, k, pitch);
  GPU_CHECK();
}

void entropy(const void *logits, bool bf16, const int64_t *target, float *maximum,
             float *inverse, float *loss, int rows, int width, int64_t pitch, float *partial) {
  constexpr int n = head_detail::threads;
  int tiles = (width + ce_block - 1) / ce_block;
  const dim3 grid(tiles, rows);
  auto launch = [&](auto z) {
    head_detail::partials<<<grid, n, 0, GPU_STREAM()>>>(z, width, pitch, partial);
    GPU_CHECK();
    head_detail::finish<<<rows, n, 0, GPU_STREAM()>>>(z, width, pitch, target, maximum, inverse,
                                                     loss, partial, tiles);
    GPU_CHECK();
  };
  if (bf16) launch(static_cast<const Bits *>(logits));
  else launch(static_cast<const float *>(logits));
}

void entropy_backward(const void *logits, bool bf16, const int64_t *target,
                      const float *maximum, const float *inverse, const float *dy, void *out,
                      int rows, int width, int64_t pitch, int64_t start, int64_t vocab) {
  constexpr int n = head_detail::threads;
  const dim3 grid((width + n - 1) / n, rows);
  auto launch = [&](auto z, auto dst) {
    head_detail::gradient<<<grid, n, 0, GPU_STREAM()>>>(z, width, pitch, target, maximum, inverse,
                                                       dy, dst, start, vocab);
    GPU_CHECK();
  };
  if (bf16) launch(static_cast<const Bits *>(logits), static_cast<Bits *>(out));
  else launch(static_cast<const float *>(logits), static_cast<float *>(out));
}

void adam(AdamBatch batch, int count, double lr, double wd, double beta1, double beta2, double eps) {
  head_detail::update<<<count, head_detail::threads, 0, GPU_STREAM()>>>(
      batch, float(lr), float(1. - lr * wd), float(1. - beta1), float(1. - beta2),
      float(beta1), float(beta2), float(std::log(beta1)), float(std::log(beta2)), float(eps));
  GPU_CHECK();
}
} // namespace infini::ops::aten_ops::gpu
