#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include "deterministic.h"
#include "../../../common/deterministic_convolution_backward/kernels.h"

namespace {
constexpr int patch = 14;
constexpr int features = 3 * patch * patch;

// Map the conceptual [position, feature] matrix to NCHW without materializing it.
__device__ inline int pixel(int position, int feature, int ow, int width, int plane) {
  const int row = position / ow * patch + feature / patch % patch;
  const int col = position % ow * patch + feature % patch;
  return feature / (patch * patch) * plane + row * width + col;
}

// patches(dX) = transpose(dY) * W.
// One block computes 32 x 32 outputs, one thread owns 2 x 2, and each
// accumulator visits the reduction dimension in order. No cross-block sums.
__global__ void patch_input(const float *dy, const float *weight, float *result, Geometry g) {
  constexpr int tile = 32, step = 16;
  __shared__ float left[step][tile + 1];
  __shared__ float right[step][tile];
  const int positions = g.oh * g.ow;
  const int rows = positions;
  const int depth = g.cout;
  const int r = blockIdx.y * tile, c = blockIdx.x * tile;
  const int tid = threadIdx.x, x = tid % 16, y = tid / 16;
  const int col = tid % tile, k = tid / tile;
  float acc[2][2] = {};
  for (int start = 0; start < depth; start += step) {
#pragma unroll
    for (int i = 0; i < step; i += 8) {
      left[k + i][col] = start + k + i < depth && r + col < rows
          ? dy[(start + k + i) * positions + r + col] : 0.f;
      right[k + i][col] = start + k + i < depth && c + col < features
          ? weight[(start + k + i) * features + c + col] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < step; ++t) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
          acc[i][j] = fmaf(left[t][y + i * 16], right[t][x + j * 16], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row = r + y + i * 16, col_out = c + x + j * 16;
      if (row < rows && col_out < features) {
        const int offset = pixel(row, col_out, g.ow, g.w, g.h * g.w);
        result[offset] = acc[i][j];
      }
    }
  return;
}

// dW must keep the same FP32 reduction tree as deterministic_weight_gradient.
// Each thread owns four of the original 256 lanes. Reuse each X and dY
// sample across a small output tile before folding the lanes in the old order.
template<int Channels, int Columns>
__global__ void patch_weight(const float *input, const float *dy, float *dw, Geometry g) {
  constexpr int lanes = 64;
  constexpr int outputs = Channels * Columns;
  const int positions = g.oh * g.ow, lane = threadIdx.x;
  const int first = blockIdx.y * Channels, column = blockIdx.x * Columns;
  float sums[4][outputs] = {};
  for (int start = lane; start < positions; start += 256) {
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int pos = start + part * lanes;
      if (pos >= positions) continue;
      float values[Columns];
#pragma unroll
      for (int j = 0; j < Columns; ++j)
        values[j] = input[pixel(pos, column + j, g.ow, g.w, g.h * g.w)];
#pragma unroll
      for (int i = 0; i < Channels; ++i) {
        if (first + i >= g.cout) continue;
        const float grad = dy[(first + i) * positions + pos];
#pragma unroll
        for (int j = 0; j < Columns; ++j) {
          auto &acc = sums[part][i * Columns + j];
          acc = fmaf(values[j], grad, acc);
        }
      }
    }
  }
  __shared__ float partial[outputs][lanes];
#pragma unroll
  for (int i = 0; i < outputs; ++i)
    partial[i][lane] = (sums[0][i] + sums[2][i]) + (sums[1][i] + sums[3][i]);
#pragma unroll
  for (int offset = lanes / 2; offset > 0; offset /= 2) {
    __syncthreads();
    if (lane < offset) {
#pragma unroll
      for (int i = 0; i < outputs; ++i) partial[i][lane] += partial[i][lane + offset];
    }
  }
  __syncthreads();
  if (lane < outputs && first + lane / Columns < g.cout)
    dw[(first + lane / Columns) * features + column + lane % Columns] = partial[lane][0];
  return;
}

// Each group of eight threads reads one half of a patch row. Only seven
// threads read pixels. The last thread participates in the block barriers.
// For a fixed column, thread groups cover residues 0..31. Combine the
// eight partial sums in registers down to offset 32, then finish in LDS.
template<int Channels, int Lanes>
__global__ void patch_weight_32(const float *input, const float *dy, float *dw) {
  constexpr int side = 32 * patch, positions = 32 * 32;
  constexpr int parts = 256 / Lanes;
  static_assert(patch == 14 && 1024 % Channels == 0 && 256 % Lanes == 0);
  static_assert(Channels <= Lanes && Lanes <= 32);
  const int thread = threadIdx.x, lane = thread / 8, column = thread % 8;
  const int feature = blockIdx.y * 7 + column, first = blockIdx.x * Channels;
  float sums[parts][Channels] = {};
  if (column < 7) {
#pragma unroll
    for (int part = 0; part < parts; ++part) {
      const int pos = lane + part * Lanes;
      const int base = pixel(pos, feature, 32, side, side * side);
#pragma unroll
      for (int start = 0; start < positions; start += 256) {
        const float value = input[base + start / 32 * patch * side];
#pragma unroll
        for (int i = 0; i < Channels; ++i) {
          const float grad = dy[(first + i) * positions + start + pos];
          sums[part][i] = fmaf(value, grad, sums[part][i]);
        }
      }
    }
  }
#pragma unroll
  for (int offset = parts / 2; offset > 0; offset /= 2)
#pragma unroll
    for (int j = 0; j < offset; ++j)
#pragma unroll
      for (int i = 0; i < Channels; ++i)
        sums[j][i] += sums[j + offset][i];

  __shared__ float partial[Channels][8 * Lanes];
#pragma unroll
  for (int i = 0; i < Channels; ++i)
    partial[i][thread] = sums[0][i];
#pragma unroll
  for (int offset = Lanes / 2; offset > 0; offset /= 2) {
    __syncthreads();
    if (lane < offset) {
#pragma unroll
      for (int i = 0; i < Channels; ++i)
        partial[i][thread] += partial[i][thread + offset * 8];
    }
  }
  __syncthreads();
  if (lane < Channels && column < 7)
    dw[(first + lane) * features + feature] = partial[lane][column];
  return;
}

// One block owns a 4x4 channel tile at one filter tap. Consecutive
// lanes traverse spatial positions. Retain the original 256 independent
// FMA chains and fold offsets 128 and 64 in registers before using LDS.
template<int Side>
__global__ void spatial_weight(const float *input, const float *dy, float *dw,
                               int cin, int cout) {
  constexpr int plane = Side * Side;
  const int lane = threadIdx.x;
  const int ic = blockIdx.x * 4, oc = blockIdx.y * 4;
  const int tap = blockIdx.z;
  float sums[4][16] = {};
  for (int start = lane; start < 32 * plane; start += 256) {
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int pos = start + 64 * part;
      if (pos >= 32 * plane) continue;
      const int n = pos / plane, p = pos % plane;
      const int y = p / Side + tap / 3 - 1, x = p % Side + tap % 3 - 1;
      // Skip padding even for nonfinite gradients.
      if (unsigned(y) >= Side || unsigned(x) >= Side) continue;
      float values[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        values[j] = input[((n * cin + ic + j) * Side + y) * Side + x];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float grad = dy[(n * cout + oc + i) * plane + p];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          auto &acc = sums[part][4 * i + j];
          acc = fmaf(values[j], grad, acc);
        }
      }
    }
  }
  __shared__ float partial[16][64];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    partial[i][lane] = (sums[0][i] + sums[2][i]) + (sums[1][i] + sums[3][i]);
#pragma unroll
  for (int offset = 32; offset; offset /= 2) {
    __syncthreads();
    if (lane < offset) {
#pragma unroll
      for (int i = 0; i < 16; ++i) partial[i][lane] += partial[i][lane + offset];
    }
  }
  __syncthreads();
  if (lane < 16)
    dw[((oc + lane / 4) * cin + ic + lane % 4) * 9 + tap] = partial[lane][0];
  return;
}

// For a single image each channel of dY is contiguous. Preserve the
// original 256-way reduction order with four partial sums per thread.
__global__ void patch_bias(const float *dy, float *db, int positions) {
  const int lane = threadIdx.x;
  const auto *channel = dy + blockIdx.x * positions;
  float sums[4] = {};
  for (int start = lane; start < positions; start += 256) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (start + i * 64 < positions) sums[i] += channel[start + i * 64];
  }
  __shared__ float partial[64];
  partial[lane] = (sums[0] + sums[2]) + (sums[1] + sums[3]);
#pragma unroll
  for (int offset = 32; offset > 0; offset /= 2) {
    __syncthreads();
    if (lane < offset) partial[lane] += partial[lane + offset];
  }
  if (!lane) db[blockIdx.x] = partial[0];
  return;
}

} // namespace

cudaError_t hygon_deterministic_conv_backward(
    const float *input, const float *weight, const float *dy,
    float *dx, int dx_count, float *dw, int dw_count, float *db,
    HygonConvGeometry v, cudaStream_t stream) {
  Geometry g{v.batch, v.cin, v.cout, v.h, v.w, v.oh, v.ow, v.kh, v.kw,
             v.sh, v.sw, v.ph, v.pw, v.depthwise};
  const bool patches = hygon_rgb_patches(v);
  if (dx && patches) {
    const dim3 grid((features + 31) / 32, (g.oh * g.ow + 31) / 32);
    patch_input<<<grid, 256, 0, stream>>>(dy, weight, dx, g);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  } else if (dx) {
    const int blocks = std::min(65535, (dx_count - 1) / reduction_threads + 1);
    deterministic_input_gradient<<<blocks, reduction_threads, 0, stream>>>(
        weight, dy, dx, g, dx_count);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  if (db && patches) {
    patch_bias<<<g.cout, 64, 0, stream>>>(dy, db, g.oh * g.ow);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  } else if (db) {
    deterministic_weight_gradient<true><<<std::min(65535, g.cout), reduction_threads, 0, stream>>>(
        nullptr, dy, db, g, g.cout);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  if (dw && !g.depthwise && g.batch == 32 && g.kh == 3 && g.kw == 3 &&
      g.sh == 1 && g.sw == 1 && g.ph == 1 && g.pw == 1 && g.h == g.w &&
      g.oh == g.h && g.ow == g.w && g.cin % 4 == 0 && g.cout % 4 == 0 &&
      (g.h == 2 || g.h == 4 || g.h == 8 || g.h == 16) &&
      g.cout == std::min(512, 2048 / g.h) &&
      (g.cin == g.cout || (g.h != 2 && g.cin == g.cout / 2))) {
    const dim3 grid(g.cin / 4, g.cout / 4, 9);
    if (g.h == 2)
      spatial_weight<2><<<grid, 64, 0, stream>>>(input, dy, dw, g.cin, g.cout);
    else if (g.h == 4)
      spatial_weight<4><<<grid, 64, 0, stream>>>(input, dy, dw, g.cin, g.cout);
    else if (g.h == 8)
      spatial_weight<8><<<grid, 64, 0, stream>>>(input, dy, dw, g.cin, g.cout);
    else
      spatial_weight<16><<<grid, 64, 0, stream>>>(input, dy, dw, g.cin, g.cout);
    return cudaGetLastError();
  }
  if (dw && patches && g.oh == 32 && g.ow == 32 && g.cout == 1024) {
    constexpr int channels = 8, lanes = 32;
    const dim3 grid(1024 / channels, features / 7);
    patch_weight_32<channels, lanes><<<grid, lanes * 8, 0, stream>>>(input, dy, dw);
    return cudaGetLastError();
  }
  if (dw && patches) {
    constexpr int channels = 4, columns = 4;
    static_assert(features % columns == 0 && channels * columns <= 64);
    const dim3 grid(features / columns, (g.cout + channels - 1) / channels);
    patch_weight<channels, columns><<<grid, 64, 0, stream>>>(input, dy, dw, g);
    return cudaGetLastError();
  }
  if (dw) {
    deterministic_weight_gradient<<<std::min(65535, dw_count), reduction_threads, 0, stream>>>(
        input, dy, dw, g, dw_count);
    return cudaGetLastError();
  }
  return cudaSuccess;
}
