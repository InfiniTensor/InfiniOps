#pragma once
#include "patch.h"
#include "norm_reduce.h"
#include "bfloat16.h"
#include <cmath>

namespace infini::ops::aten_ops::gpu {
namespace patch_detail {
// The patch and its inverse use the same permutation. Copy paired lanes
// for an even patch width and consume both directions in one launch.
template<int Edge>
__global__ void permute(const unsigned *x, unsigned *packed,
                        const unsigned *dp, unsigned *dx, int width, int count,
                        const Bits *dy, Bits *dbias, int patches, int channels) {
  constexpr int span = Edge / 2, plane = Edge * span, depth = 3 * plane;
  if (blockIdx.x < (count + 255) / 256) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const int patch = i / depth, local = i % depth;
    const int y = patch / width, col = patch % width;
    const int image = (local / plane) * (count / 3) +
                      (y * Edge + local % plane / span) * (width * span) +
                      col * span + local % span;
    if (dp) dx[image] = dp[i];
    packed[i] = x[image];
    return;
  }
  // Independent reduction blocks occupy the tail of the launch.
  const int t = threadIdx.x;
  const int col = (blockIdx.x - (count + 255) / 256) * 16 + t % 16;
  float sum = 0;
  for (int row = t / 16; row < patches; row += 16)
    sum += widen(dy[row * channels + col]);
  __shared__ float partial[256];
  partial[t] = sum;
  __syncthreads();
#pragma unroll
  for (int s = 128; s >= 16; s /= 2) {
    if (t < s) partial[t] += partial[t + s];
    __syncthreads();
  }
  if (t < 16) dbias[col] = narrow(partial[t]);
}

// In POST, map the packed normalization column back to its pixel.
// PRE statistics and all already packed tensors stay in input order.
__device__ __forceinline__ int input_index(const PatchRows &a, int row, int col) {
  if (a.packed || a.pre) return row * a.width + col;
  const int channels = a.width / 4;
  const int tiles = a.grid_width / 2;
  const int start = (row / tiles * a.grid_width + row % tiles) * 2;
  const int skip = col < 2 * channels ? 0 : a.grid_width - 2;
  return (start + skip) * channels + col;
}

__device__ __forceinline__ int output_start(const PatchRows &a, int row) {
  if (a.packed || !a.pre) return row * a.width;
  const int y = row / a.grid_width, x = row % a.grid_width;
  const int block = y / 2 * (a.grid_width / 2) + x / 2;
  return (4 * block + 2 * (y % 2) + x % 2) * a.width;
}

template<int Threads, int Items, bool Backward>
__global__ void merge(PatchRows a) {
  const int row = blockIdx.x, packed = output_start(a, row);
  float x[Items], grad[Items], sum = 0.f, dot = 0.f;
  const float saved_mean = Backward ? a.mean[row] : 0.f;
  const float saved_r = Backward ? a.inverse[row] : 0.f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = threadIdx.x + i * Threads;
    if (col >= a.width) break;
    const float v = widen(a.x[input_index(a, row, col)]);
    if constexpr (Backward) {
      x[i] = (v - saved_mean) * saved_r;
      grad[i] = widen(a.dy[packed + col]) * widen(a.weight[col]);
      sum += grad[i];
      dot += grad[i] * x[i];
    } else {
      x[i] = v;
      sum += v;
    }
  }
  const float mean = norm_detail::block_sum<Threads>(sum) / a.width;
  if constexpr (!Backward) {
    // A centered second pass keeps variance accurate even for a large bias.
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      if (threadIdx.x + i * Threads >= a.width) break;
      x[i] -= mean;
      dot += x[i] * x[i];
    }
  }
  const float projection = norm_detail::block_sum<Threads, 1>(dot) / a.width;
  const float r = Backward ? saved_r : rsqrtf(projection + a.eps);
  if (!Backward && threadIdx.x == 0) {
    a.mean[row] = mean;
    a.inverse[row] = r;
  }
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = threadIdx.x + i * Threads;
    if (col >= a.width) break;
    if constexpr (Backward) {
      const float dx = (grad[i] - mean - x[i] * projection) * r;
      a.out[input_index(a, row, col)] = narrow(dx);
    } else {
      a.out[packed + col] = narrow(x[i] * r * widen(a.weight[col]) + widen(a.bias[col]));
    }
  }
}

// One block owns all channels of a non-overlapping 4x4 patch.
template<bool Backward>
__global__ void pool(PatchRows a) {
  constexpr int threads = 256, items = 5;
  const int row = blockIdx.x, tiles = a.grid_width / 4;
  const int start = (row / tiles * a.grid_width + row % tiles) * 4 * a.width;
  const float saved = Backward ? a.inverse[row] : 0.f;
  float x[items], grad[items], dot = 0.f;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * threads;
    if (col >= a.width) break;
    const int index = row * a.width + col;
    if constexpr (Backward) {
      x[i] = widen(a.x[a.pooled_transposed ? col * a.rows + row : index]) * saved;
      grad[i] = widen(a.dy[index]) * (1.f + widen(a.weight[col]));
      dot += x[i] * grad[i];
    } else {
      float sum = 0.f;
#pragma unroll
      for (int dy = 0; dy < 4; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 4; ++dx)
          sum += widen(a.x[start + (dy * a.grid_width + dx) * a.width + col]);
      }
      const Bits pooled = narrow(sum * 0.0625f);
      a.pooled[index] = pooled;
      x[i] = widen(pooled);
      dot += x[i] * x[i];
    }
  }
  const float mean = norm_detail::block_sum<threads>(dot) / a.width;
  const float r = Backward ? saved : rsqrtf(mean + a.eps);
  if (!Backward && threadIdx.x == 0) a.inverse[row] = r;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * threads;
    if (col >= a.width) break;
    if constexpr (Backward) {
      const Bits pooled_grad = narrow((grad[i] - mean * x[i]) * r);
      const Bits dx = narrow(widen(pooled_grad) * 0.0625f);
#pragma unroll
      for (int y = 0; y < 4; ++y) {
#pragma unroll
        for (int z = 0; z < 4; ++z)
          a.out[start + (y * a.grid_width + z) * a.width + col] = dx;
      }
    } else {
      a.out[row * a.width + col] = narrow(x[i] * r * (1.f + widen(a.weight[col])));
    }
  }
}

template<bool Pool>
__global__ void parameters(PatchRows a) {
  __shared__ float ds[256], db[256];
  const int t = threadIdx.x, col = blockIdx.x * 16 + t % 16;
  float scale = 0.f, bias = 0.f;
  for (int row = t / 16; row < a.rows; row += 16) {
    const int src = Pool ? (a.pooled_transposed ? col * a.rows + row : row * a.width + col)
                         : input_index(a, row, col);
    const int dst = Pool ? row * a.width : output_start(a, row);
    const float dy = widen(a.dy[dst + col]);
    if (a.dw) {
      const float m = Pool ? 0.f : a.mean[row];
      scale += dy * ((widen(a.x[src]) - m) * a.inverse[row]);
    }
    if constexpr (!Pool) bias += dy;
  }
  ds[t] = scale;
  if constexpr (!Pool) db[t] = bias;
  __syncthreads();
#pragma unroll
  for (int stride = 128; stride >= 16; stride >>= 1) {
    if (t < stride) {
      ds[t] += ds[t + stride];
      if constexpr (!Pool) db[t] += db[t + stride];
    }
    __syncthreads();
  }
  if (t < 16) {
    if (a.dw) a.dw[col] = narrow(ds[t]);
    if (!Pool && a.dbias) a.dbias[col] = narrow(db[t]);
  }
}

template<int Threads, int Items>
void launch_merge(const PatchRows &a) {
  auto stream = GPU_STREAM();
  if (a.dy) merge<Threads, Items, true><<<a.rows, Threads, 0, stream>>>(a);
  else merge<Threads, Items, false><<<a.rows, Threads, 0, stream>>>(a);
  GPU_CHECK();
  if (a.dw || a.dbias) {
    parameters<false><<<a.width / 16, 256, 0, stream>>>(a);
    GPU_CHECK();
  }
}
} // namespace patch_detail

void project_layout(const void *x, void *packed, const void *dp, void *dx,
                    int width, int count, const void *dy, void *dbias, int channels) {
  const int blocks = (count / 2 + 255) / 256 + (dbias ? channels / 16 : 0);
  patch_detail::permute<14><<<blocks, 256, 0, GPU_STREAM()>>>(
      static_cast<const unsigned *>(x), static_cast<unsigned *>(packed),
      static_cast<const unsigned *>(dp), static_cast<unsigned *>(dx),
      width / 14, count / 2, static_cast<const Bits *>(dy), static_cast<Bits *>(dbias),
      count / (3 * 14 * 14), channels);
  GPU_CHECK();
}

void merge_norm(const PatchRows &a) {
  if (a.width <= 1280) patch_detail::launch_merge<256, 5>(a);
  else patch_detail::launch_merge<512, 10>(a);
}

void pool_norm(const PatchRows &a) {
  auto stream = GPU_STREAM();
  if (a.dy) patch_detail::pool<true><<<a.rows, 256, 0, stream>>>(a);
  else patch_detail::pool<false><<<a.rows, 256, 0, stream>>>(a);
  GPU_CHECK();
  if (a.dw) {
    patch_detail::parameters<true><<<a.width / 16, 256, 0, stream>>>(a);
    GPU_CHECK();
  }
}
} // namespace infini::ops::aten_ops::gpu
