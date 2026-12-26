#pragma once

#include "../../../common/cuda_style/gated_delta_rule/scan.cuh"

namespace infini::ops::metax_delta::folded {
namespace gd = cuda_style::gated_delta;
constexpr int width = 128;
constexpr int window = 12;
constexpr int columns = 4;
constexpr int tiles = width / columns;
constexpr int fields = 2 * width + 2; // dq, dk, dg, dbeta

// Each lane owns several original 32-lane positions. Keep the four-term
// dot products intact and do only the high XOR stages in registers.
template<int Lanes>
__device__ float reduce(float (&dot)[32 / Lanes]) {
#pragma unroll
  for (int stride = 16 / Lanes; stride; stride /= 2) {
#pragma unroll
    for (int j = 0; j < stride; ++j) dot[j] += dot[j + stride];
  }
  float total = dot[0];
#pragma unroll
  for (int d = Lanes / 2; d; d /= 2)
    total += __shfl_xor_sync(~0ULL, total, d, Lanes);
  return total;
}

// One wave processes eight value columns. The checkpoint pass omits Q
// and the output projection and stops before the final replay window.
template<class Native, bool Checkpoint>
__global__ void scan(gd::Shape s, gd::Inputs x, void *out, float *checkpoints) {
  constexpr int lanes = 8, groups = 32 / lanes;
  const int lane = threadIdx.x % lanes, head = blockIdx.y;
  const int col = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
  const int count = Checkpoint ? (s.length - 1) / window * window : s.length;
  float state[groups][4] = {};
#pragma unroll 2
  for (int t = 0; t < count; ++t) {
    const int row = t * s.heads + head;
    const float decay = expf(x.g[row]);
    float key[groups][4], dot[groups] = {}, y[groups] = {};
#pragma unroll
    for (int a = 0; a < groups; ++a) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + a * lanes + lane;
        key[a][i] = Native::load(x.k, row * width + d);
        state[a][i] *= decay;
        dot[a] += state[a][i] * key[a][i];
      }
    }
    const float u = x.beta[row] * (Native::load(x.v, row * width + col) - reduce<lanes>(dot));
#pragma unroll
    for (int a = 0; a < groups; ++a) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + a * lanes + lane;
        state[a][i] += key[a][i] * u;
        if constexpr (Checkpoint) {
          if ((t + 1) % window == 0) {
            const int group = t / window * s.heads + head;
            checkpoints[(group * width + col) * width + d] = state[a][i];
          }
        } else {
          y[a] += Native::load(x.q, row * width + d) * state[a][i];
        }
      }
    }
    if constexpr (!Checkpoint) {
      const float total = reduce<lanes>(y);
      if (!lane) Native::store(out, row * width + col, total * rsqrtf(float(width)));
    }
  }
}

// Replay R and retain the residual for the reverse pass in this block.
// Four subgroups share one wave. Every thread takes the same tail branch.
template<class Native>
__global__ void reverse(gd::Shape s, gd::Inputs x, const void *dy, void *dv,
                        const float *checkpoints, float *adjoint, float *partial,
                        int first, int count) {
  constexpr int lanes = 16, groups = 32 / lanes;
  const int lane = threadIdx.x % lanes, w = threadIdx.x / lanes;
  const int col = blockIdx.x * columns + w, head = blockIdx.y;
  const int pos = (head * width + col) * width;
  float adj[groups][4] = {}, state[groups][4] = {};
  float replay[window][groups][4], residual[window];
  __shared__ float local[columns][fields];
#pragma unroll
  for (int a = 0; a < groups; ++a) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = i * 32 + a * lanes + lane;
      if (first + count != s.length) adj[a][i] = adjoint[pos + d];
      if (first)
        state[a][i] = checkpoints[(first / window - 1) * s.heads * width * width + pos + d];
    }
  }
#pragma unroll
  for (int j = 0; j < window; ++j) {
    if (j >= count) continue;
    const int row = (first + j) * s.heads + head;
    const float decay = expf(x.g[row]);
    float dot[groups] = {}, key[groups][4];
#pragma unroll
    for (int a = 0; a < groups; ++a) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + a * lanes + lane;
        key[a][i] = Native::load(x.k, row * width + d);
        replay[j][a][i] = state[a][i] * decay;
        dot[a] += replay[j][a][i] * key[a][i];
      }
    }
    residual[j] = Native::load(x.v, row * width + col) - reduce<lanes>(dot);
    const float u = x.beta[row] * residual[j];
#pragma unroll
    for (int a = 0; a < groups; ++a) {
#pragma unroll
      for (int i = 0; i < 4; ++i) state[a][i] = replay[j][a][i] + key[a][i] * u;
    }
  }
#pragma unroll
  for (int j = window - 1; j >= 0; --j) {
    if (j >= count) continue;
    const int row = (first + j) * s.heads + head;
    const int offset = row * width + col;
    const float decay = expf(x.g[row]);
    const float grad = rsqrtf(float(width)) * Native::load(dy, offset);
    const float u = x.beta[row] * residual[j];
    float ak[groups] = {}, key[groups][4];
#pragma unroll
    for (int a = 0; a < groups; ++a) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + a * lanes + lane;
        key[a][i] = Native::load(x.k, row * width + d);
        adj[a][i] += grad * Native::load(x.q, row * width + d);
        ak[a] += adj[a][i] * key[a][i];
      }
    }
    const float du = reduce<lanes>(ak), dr = du * x.beta[row];
    float dg[groups] = {};
#pragma unroll
    for (int a = 0; a < groups; ++a) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + a * lanes + lane;
        const float r = replay[j][a][i];
        local[w][d] = (r + key[a][i] * u) * grad;
        local[w][width + d] = adj[a][i] * u - r * dr;
        const float prior = adj[a][i] - key[a][i] * dr;
        dg[a] += prior * r;
        adj[a][i] = prior * decay;
      }
    }
    const float total = reduce<lanes>(dg);
    if (!lane) {
      Native::store(dv, offset, dr);
      local[w][2 * width] = total;
      local[w][2 * width + 1] = du * residual[j];
    }
    __syncthreads();
    const int start = ((j * s.heads + head) * tiles + blockIdx.x) * fields;
#pragma unroll
    for (int d = threadIdx.x; d < fields; d += columns * lanes) {
      float v = 0;
#pragma unroll
      for (int c = 0; c < columns; ++c) v += local[c][d];
      partial[start + d] = v;
    }
    __syncthreads();
  }
  if (first) {
#pragma unroll
    for (int a = 0; a < groups; ++a) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        adjoint[pos + i * 32 + a * lanes + lane] = adj[a][i];
    }
  }
}

// Partials are token-major, like the outputs. Preserve ascending tile order.
template<class Native>
__global__ void finish(int first_row, const float *partial, gd::Gradients grad) {
  const int row = first_row + blockIdx.x, d = threadIdx.x;
  const float *base = partial + blockIdx.x * tiles * fields;
  float value = 0;
#pragma unroll
  for (int i = 0; i < tiles; ++i) value += base[i * fields + d];
  if (d < width) Native::store(grad.dq, row * width + d, value);
  else Native::store(grad.dk, row * width + d - width, value);
  if (d < 2) {
    float gate = 0;
#pragma unroll
    for (int i = 0; i < tiles; ++i) gate += base[i * fields + 2 * width + d];
    (d ? grad.dbeta : grad.dg)[row] = gate;
  }
}
} // namespace infini::ops::metax_delta::folded
