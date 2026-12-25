#pragma once
#include "sequence.h"
#include "bfloat16.h"
#include <cmath>

namespace infini::ops::aten_ops::gpu {
namespace sequence_detail {
template<bool Backward>
__global__ void decay_gate(DeltaGateArgs args) {
  const int h = blockIdx.x, t = threadIdx.x;
  const float coeff = -expf(widen(args.log_weight[h]));
  float dlog = 0, dbias = 0;
  for (int row = t; row < args.tokens; row += blockDim.x) {
    const int i = row * args.heads + h;
    const float z = widen(args.a[i]) + widen(args.bias[h]);
    const float u = z * args.beta;
    const float s = widen(narrow(1.f / (1.f + expf(-widen(args.b[i])))));
    const float soft = u > args.threshold ? z : log1pf(expf(u)) / args.beta;
    if constexpr (!Backward) {
      args.decay[i] = coeff * soft;
      args.rate[i] = s;
    } else {
      const float g = args.dg[i] * coeff;
      const float dz = u > args.threshold ? g : g / (1.f + expf(-u));
      args.da[i] = narrow(dz);
      args.db[i] = narrow(widen(narrow(args.dbeta[i])) * s * (1.f - s));
      dbias += dz;
      dlog += g * soft;
    }
  }
  if constexpr (Backward) {
    if (!args.dlog && !args.dbias) return;
    __shared__ float dl[128], db[128];
    dl[t] = dlog;
    db[t] = dbias;
    __syncthreads();
#pragma unroll
    for (int step = 64; step > 0; step >>= 1) {
      if (t < step) {
        dl[t] += dl[t + step];
        db[t] += db[t + step];
      }
      __syncthreads();
    }
    if (t == 0) {
      if (args.dlog) args.dlog[h] = narrow(dl[0]);
      if (args.dbias) args.dbias[h] = narrow(db[0]);
    }
  }
}

// A block owns 32 channels through the entire short sequence. Load the
// possibly transposed input once and share rounded du between dx and dw.
template<bool Backward>
__global__ void causal(Convolution args) {
  constexpr int tile = 32, lanes = 8;
  __shared__ Bits x[256][tile + 1];
  __shared__ Bits du[Backward ? 256 : 1][tile + 1];
  __shared__ float parts[lanes][4][tile];
  const int tid = threadIdx.x, lane = tid / tile, col = tid % tile;
  const int base = blockIdx.x * tile;
  const int c = base + col;
  const int n = args.tokens;
  if (args.token_stride == 1) {
    for (int i = tid; i < n * tile; i += lanes * tile) {
      const int ch = i / n, row = i % n;
      x[row][ch] = args.input[(base + ch) * args.channel_stride + row];
    }
  } else {
    for (int t = lane; t < n; t += lanes)
      x[t][col] = args.input[t * args.token_stride + c * args.channel_stride];
  }
  float w[4], dw[4] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) w[j] = widen(args.weight[4 * c + j]);
  __syncthreads();
  for (int t = lane; t < n; t += lanes) {
    float z = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (t + j >= 3) z += widen(x[t + j - 3][col]) * w[j];
    z = widen(narrow(z));
    const float denom = 1.f + expf(-z);
    const int i = t * args.channels + c;
    if constexpr (!Backward) {
      args.output[i] = narrow(z / denom);
    } else {
      const float s = 1.f / denom;
      const Bits grad = narrow(widen(args.dy[i]) * s * (1.f + z * (1.f - s)));
      du[t][col] = grad;
      if (args.dw) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (t + j >= 3) dw[j] += widen(grad) * widen(x[t + j - 3][col]);
      }
    }
  }
  if constexpr (Backward) {
    if (args.dw) {
#pragma unroll
      for (int j = 0; j < 4; ++j) parts[lane][j][col] = dw[j];
    }
    __syncthreads();
    for (int t = lane; t < n; t += lanes) {
      float grad = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (t + j < n) grad += widen(du[t + j][col]) * w[3 - j];
      args.output[t * args.channels + c] = narrow(grad);
    }
    if (args.dw && lane < 4) {
      float sum = 0;
#pragma unroll
      for (int k = 0; k < lanes; ++k) sum += parts[k][lane][col];
      args.dw[c * 4 + lane] = narrow(sum);
    }
  }
}
} // namespace sequence_detail

void delta_gate(DeltaGateArgs args) {
  if (args.dg) sequence_detail::decay_gate<true><<<args.heads, 128, 0, GPU_STREAM()>>>(args);
  else sequence_detail::decay_gate<false><<<args.heads, 128, 0, GPU_STREAM()>>>(args);
  GPU_CHECK();
}

void depthwise(Convolution args) {
  if (args.dy) sequence_detail::causal<true><<<args.channels / 32, 256, 0, GPU_STREAM()>>>(args);
  else sequence_detail::causal<false><<<args.channels / 32, 256, 0, GPU_STREAM()>>>(args);
  GPU_CHECK();
}
} // namespace infini::ops::aten_ops::gpu

#ifdef INFINIOPS_ATEN_INVERSE_ROWS
namespace infini::ops::aten_ops::gpu {
namespace {
// One subgroup solves a row of Y(I-X)=I. Each lane keeps up to five
// entries, so there is no global workspace or CPU-side substitution loop.
template<int Packs>
__global__ void invert_rows(const float *x, float *out, int width) {
  int row = blockIdx.x * 2 + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int base = blockIdx.y * width * width;
  float y[Packs];
#pragma unroll
  for (int p = 0; p < Packs; ++p) y[p] = row == lane + 32 * p ? 1.f : 0.f;
#pragma unroll
  for (int p = Packs - 1; p >= 0; --p) {
    for (int j = 31; j >= 0; --j) {
      int k = p * 32 + j;
      if (k >= width || k > int(blockIdx.x * 2 + 1)) continue;
#if defined(__HIPCC__)
      float a = __shfl(y[p], j, 32);
#else
      float a = __shfl_sync(~0ULL, y[p], j, 32);
#endif
#pragma unroll
      for (int q = 0; q <= p; ++q) {
        int col = q * 32 + lane;
        if (col < k) y[q] += a * x[base + k * width + col];
      }
    }
  }
#pragma unroll
  for (int p = 0; p < Packs; ++p)
    if (lane + 32 * p < width) out[base + row * width + lane + 32 * p] = y[p];
}
} // namespace

void inverse_rows(const float *x, float *y, int batch, int width) {
  dim3 grid(width / 2, batch);
  if (width <= 96) invert_rows<3><<<grid, 64, 0, GPU_STREAM()>>>(x, y, width);
  else invert_rows<5><<<grid, 64, 0, GPU_STREAM()>>>(x, y, width);
  GPU_CHECK();
}
} // namespace infini::ops::aten_ops::gpu
#endif
