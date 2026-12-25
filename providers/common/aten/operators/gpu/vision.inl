#pragma once
#include "bfloat16.h"
#include "vision.h"
#include <cmath>
#include <cstdint>

namespace infini::ops::aten_ops::gpu {
namespace {
// In short multimodal sequences every block can cheaply mark all image
// positions. Only one block owns each text ID, with no atomic BF16 updates.
__global__ void scatter_short(const int64_t *ids, const int *pos, int images,
                              const Bits *dy, Bits *table, Bits *dimage, int rows,
                              int width, int64_t padding, float scale) {
  const int row = blockIdx.x, t = threadIdx.x;
  __shared__ int image[512], matches[512], count;
  if (t < rows) image[t] = -1;
  if (t + 256 < rows) image[t + 256] = -1;
  __syncthreads();
  for (int i = t; i < images; i += 256) image[pos[i]] = i;
  __syncthreads();
  if (image[row] >= 0) {
    if (dimage)
      for (int col = t; col < width; col += 256)
        dimage[image[row] * width + col] = dy[row * width + col];
    return;
  }
  const int64_t key = ids[row];
  if (key == padding) return;
  if (t == 0) count = 0;
  __syncthreads();
  // Mark matches in parallel. Earlier occurrences own the reduction.
  for (int i = t; i < rows; i += 256)
    matches[i] = image[i] < 0 && ids[i] == key;
  __syncthreads();
  if (t == 0) {
    int n = 0;
    for (int i = 0; i < rows; ++i) {
      if (!matches[i]) continue;
      if (i < row) break;
      matches[n++] = i;
    }
    count = n;
  }
  __syncthreads();
  if (!count) return;
  for (int col = t; col < width; col += 256) {
    float sum = 0;
    for (int j = 0; j < count; ++j) sum += widen(dy[matches[j] * width + col]);
    table[key * width + col] = narrow(sum * scale);
  }
}

__global__ void copy_images(const int *pos, const Bits *dy, Bits *dimage, int width) {
  const int col = blockIdx.x * 256 + threadIdx.x, i = blockIdx.y;
  if (col < width) dimage[i * width + col] = dy[pos[i] * width + col];
}

// One writer per (unique text ID, column). Masked image rows have ID -1.
// A short run is reduced locally, with exactly one BF16 conversion.
__global__ void scatter_runs(const int64_t *keys, const int64_t *order,
                             const Bits *dy, Bits *table, int rows, int width,
                             int64_t padding, float scale) {
  const auto i = blockIdx.y;
  const auto key = keys[i];
  if (key < 0 || key == padding || (i && keys[i - 1] == key)) return;
  const auto col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  float sum = 0;
  for (int j = i; j < rows && keys[j] == key; ++j)
    sum += widen(dy[order[j] * width + col]);
  table[key * width + col] = narrow(sum * scale);
}

template<int N> struct alignas(N * sizeof(Bits)) BiasPack {
  Bits lanes[N];
};

template<int Kind, int N>
__global__ void bias_rows(const BiasPack<N> *x, const BiasPack<N> *bias, BiasPack<N> *y,
                          BiasPack<N> *pre, int width) {
  const auto col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const auto i = blockIdx.y * width + col;
  auto a = x[i], b = bias[col];
  BiasPack<N> out, z;
#pragma unroll
  for (int j = 0; j < N; ++j) {
    z.lanes[j] = narrow(widen(a.lanes[j]) + widen(b.lanes[j]));
    const float v = widen(z.lanes[j]);
    if constexpr (Kind == 0) {
      out.lanes[j] = narrow((0.5f * v) * (1.f + erff(0.7071067811865475f * v)));
    } else if constexpr (Kind == 1) {
      const float t = tanhf(0.7978845608028654f * (v + 0.044715f * (v * v * v)));
      out.lanes[j] = narrow((0.5f * v) * (1.f + t));
    } else {
      const float p = widen(narrow(1.702f * v));
      out.lanes[j] = narrow(v * widen(narrow(1.f / (1.f + expf(-p)))));
    }
  }
  if (pre) pre[i] = z;
  y[i] = out;
}

template<int N>
void launch_bias(const void *x, const void *bias, void *y, void *pre, int rows, int width, int act) {
  using P = BiasPack<N>;
  auto src = static_cast<const P *>(x), b = static_cast<const P *>(bias);
  auto dst = static_cast<P *>(y), saved = static_cast<P *>(pre);
  width /= N;
  const dim3 grid((width + 127) / 128, rows);
  if (act == 0) bias_rows<0, N><<<grid, 128, 0, GPU_STREAM()>>>(src, b, dst, saved, width);
  else if (act == 1) bias_rows<1, N><<<grid, 128, 0, GPU_STREAM()>>>(src, b, dst, saved, width);
  else bias_rows<2, N><<<grid, 128, 0, GPU_STREAM()>>>(src, b, dst, saved, width);
  GPU_CHECK();
}

// Position indices are sorted. Resolve the source before reading any
// embedding row, since an image placeholder need not be a vocabulary ID.
__global__ void embed_rows(const int64_t *ids, const Bits *table, const Bits *image,
                           const int *positions, Bits *y, int width, int count, float scale) {
  const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  int lo = 0, hi = count;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (positions[mid] < row) lo = mid + 1;
    else hi = mid;
  }
  if (lo < count && positions[lo] == row)
    y[row * width + col] = image[lo * width + col];
  else
    y[row * width + col] = narrow(widen(table[ids[row] * width + col]) * scale);
}

template<int Kind>
__device__ float derivative(float g, float x) {
  if constexpr (Kind == 0)
    return g * (0.5f * (1.f + erff(x * 0.7071067811865475f)) +
                x * 0.3989422804014327f * expf(-0.5f * x * x));
  else if constexpr (Kind == 2) {
    // Match BF16 autograd at each product, including (1 - sigmoid).
    const float p = widen(narrow(1.702f * x));
    const float s = widen(narrow(1.f / (1.f + expf(-p))));
    const float ds = widen(narrow(g * x));
    const float t = widen(narrow(ds * widen(narrow(1.f - s))));
    return widen(narrow(g * s)) + widen(narrow(1.702f * widen(narrow(t * s))));
  } else {
    constexpr float a = 0.7978845608028654f, c = 0.044715f;
    const float t = tanhf(a * (x + c * (x * x * x)));
    return g * (0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * a * (1.f + 3.f * c * x * x));
  }
}

// Each tile owns sixteen columns over up to 128 rows. Accumulate the
// rounded activation gradient into FP32 bias partials, without a full cast.
template<int Kind>
__global__ void bias_grad_rows(const Bits *dy, const Bits *pre, Bits *dx,
                               int rows, int width, float *partial) {
  int lane = threadIdx.x / 16, col = blockIdx.x * 16 + threadIdx.x % 16;
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int row = blockIdx.y * 128 + j * 16 + lane;
    if (row < rows) {
      const int i = row * width + col;
      const Bits grad = narrow(derivative<Kind>(widen(dy[i]), widen(pre[i])));
      dx[i] = grad;
      sum += widen(grad);
    }
  }
  if (!partial) return;
  __shared__ float scratch[256];
  scratch[threadIdx.x] = sum;
  __syncthreads();
#pragma unroll
  for (int step = 128; step >= 16; step >>= 1) {
    if (threadIdx.x < step) scratch[threadIdx.x] += scratch[threadIdx.x + step];
    __syncthreads();
  }
  if (!lane) partial[blockIdx.y * width + col] = scratch[threadIdx.x];
}

__global__ void sum_bias(const float *partial, Bits *db, int parts, int width) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  float sum = 0;
  for (int i = 0; i < parts; ++i) sum += partial[i * width + col];
  db[col] = narrow(sum);
}
} // namespace

void embed(const int64_t *ids, const void *table, const void *image, const int *positions,
           void *y, int rows, int width, int count, float scale) {
  const dim3 grid((width + 255) / 256, rows);
  embed_rows<<<grid, 256, 0, GPU_STREAM()>>>(ids, static_cast<const Bits *>(table),
      static_cast<const Bits *>(image), positions, static_cast<Bits *>(y), width, count, scale);
  GPU_CHECK();
}

void bias_gradient(const void *dy, const void *pre, void *dx, void *dbias,
                   int rows, int width, int kind, float *partial) {
  auto g = static_cast<const Bits *>(dy), x = static_cast<const Bits *>(pre);
  auto y = static_cast<Bits *>(dx);
  const int parts = (rows + 127) / 128;
  const dim3 grid(width / 16, parts);
  auto stream = GPU_STREAM();
  if (kind == 0) bias_grad_rows<0><<<grid, 256, 0, stream>>>(g, x, y, rows, width, partial);
  else if (kind == 2) bias_grad_rows<2><<<grid, 256, 0, stream>>>(g, x, y, rows, width, partial);
  else bias_grad_rows<1><<<grid, 256, 0, stream>>>(g, x, y, rows, width, partial);
  GPU_CHECK();
  if (dbias) {
    sum_bias<<<(width + 127) / 128, 128, 0, stream>>>(partial, static_cast<Bits *>(dbias), parts, width);
    GPU_CHECK();
  }
}


void split_embeddings(const int64_t *ids, const int *pos, int images, const void *dy,
                      void *table, void *dimage, int rows, int width, int64_t padding, float scale) {
  auto grad = static_cast<const Bits *>(dy);
  auto out = static_cast<Bits *>(dimage);
  if (table)
    scatter_short<<<rows, 256, 0, GPU_STREAM()>>>(ids, pos, images, grad, static_cast<Bits *>(table),
                                                  out, rows, width, padding, scale);
  else
    copy_images<<<dim3((width + 255) / 256, images), 256, 0, GPU_STREAM()>>>(pos, grad, out, width);
  GPU_CHECK();
}

void replace_gradient(const int64_t *keys, const int64_t *order, const void *dy, void *table,
                      int rows, int width, int64_t padding, float scale) {
  const dim3 grid((width + 127) / 128, rows);
  scatter_runs<<<grid, 128, 0, GPU_STREAM()>>>(keys, order, static_cast<const Bits *>(dy),
                                             static_cast<Bits *>(table), rows, width, padding, scale);
  GPU_CHECK();
}

void bias_activation(const void *x, const void *bias, void *y, void *pre, int rows, int width, int act) {
  const auto addresses = reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(bias) |
                         reinterpret_cast<std::uintptr_t>(y) | reinterpret_cast<std::uintptr_t>(pre);
  if (!(addresses & 7u) && !(width % 4))
    launch_bias<4>(x, bias, y, pre, rows, width, act);
  else
    launch_bias<1>(x, bias, y, pre, rows, width, act);
}
} // namespace infini::ops::aten_ops::gpu
