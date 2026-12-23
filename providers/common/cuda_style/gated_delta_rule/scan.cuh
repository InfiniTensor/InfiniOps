#pragma once
#include "geometry.h"

namespace infini::ops::cuda_style::gated_delta {
// The reduction order belongs to the numerical contract. A native
// wave may contain multiple independent 32-lane subgroups.
constexpr int warp = 32;
constexpr int threads = warp * tile;
template<class Native>
__device__ inline float sum(float value) {
#pragma unroll
  for (int d = warp / 2; d; d >>= 1)
    value += Native::shuffle_xor(value, d);
  return value;
}

// A warp owns one column. Keep S at window boundaries and recompute the
// decayed states R in just one window at a time for the reverse pass.
enum class Pass { Forward, Checkpoint, Replay };

template<class Native, int D, Pass pass>
__global__ void scan(Shape s, Inputs x, int first, int count, const float *prior,
                     void *out, float *scratch) {
  const int lane = threadIdx.x % warp;
  const int col = blockIdx.x * tile + threadIdx.x / warp;
  const int batch = blockIdx.z, head = blockIdx.y;
  float state[D / warp] = {};
  const float scale = rsqrtf(float(D));
  const auto group = std::size_t(batch)*s.heads + head;
  const auto state_index = (group*s.value + col)*D;
  if constexpr (pass == Pass::Replay) {
    if (prior) {
#pragma unroll
      for (int i = 0; i < D / warp; ++i) state[i] = prior[state_index+i*warp+lane];
    }
  }
  for (int j = 0; j < count; ++j) {
    const int t = first + j;
    const int row = (batch * s.length + t) * s.heads + head;
    const float decay = expf(x.g[row]);
    const int offset = row * s.value + col;
    float dot = 0, key[D / warp];
#pragma unroll
    for (int i = 0; i < D / warp; ++i) {
      const int d = i * warp + lane;
      key[i] = Native::load(x.k, row * D + d);
      state[i] *= decay;
      if constexpr (pass == Pass::Replay)
        scratch[((group*s.window + j)*s.value + col)*D + d] = state[i];
      dot += state[i] * key[i];
    }
    const float u = x.beta[row] * (Native::load(x.v, offset) - sum<Native>(dot));
    float y = 0;
#pragma unroll
    for (int i = 0; i < D / warp; ++i) {
      state[i] += key[i] * u;
      if constexpr (pass == Pass::Forward)
        y += Native::load(x.q,row*D + i*warp + lane) * state[i];
      if constexpr (pass == Pass::Checkpoint) {
        if ((j+1)%s.window == 0) {
          const auto base = std::size_t(j/s.window)*s.batch*s.heads*s.value*D;
          scratch[base+state_index+i*warp+lane] = state[i];
        }
      }
    }
    if constexpr (pass == Pass::Forward) {
      y = sum<Native>(y);
      if (lane == 0) Native::store(out, offset, y * scale);
    }
  }
}

// Partial derivatives for disjoint value tiles, then an ordered FP32 sum.
template<class Native, int D>
__global__ void reverse_scan(Shape s, Inputs x, const void *dy, void *dv,
                             const float *state, float *partials, float *adjoint,
                             int first, int count) {
  constexpr int width = 2*D + 2;
  __shared__ float local[tile][width];
  const int lane = threadIdx.x % warp, w = threadIdx.x / warp;
  const int col = blockIdx.x * tile + w;
  const int batch = blockIdx.z, head = blockIdx.y;
  const float scale = rsqrtf(float(D));
  float adj[D / warp] = {};
  const auto group = std::size_t(batch)*s.heads + head;
  const auto state_index = (group*s.value + col)*D;
  if (first+count != s.length) {
#pragma unroll
    for (int i = 0; i < D / warp; ++i) adj[i] = adjoint[state_index+i*warp+lane];
  }
  for (int j = count-1; j >= 0; --j) {
    const int t = first+j;
    const int row = (batch * s.length + t) * s.heads + head;
    const int offset = row * s.value + col;
    const float grad = scale * Native::load(dy, offset);
    const float decay = expf(x.g[row]);
    float rk = 0, ak = 0, r[D / warp], key[D / warp];
#pragma unroll
    for (int i = 0; i < D / warp; ++i) {
      const int d = i * warp + lane;
      key[i] = Native::load(x.k, row*D + d);
      r[i] = state[((group*s.window + j)*s.value + col)*D + d];
      adj[i] += grad * Native::load(x.q, row*D + d);
      ak += adj[i] * key[i];
      rk += r[i] * key[i];
    }
    const float residual = Native::load(x.v, offset) - sum<Native>(rk);
    const float u = x.beta[row] * residual;
    const float du = sum<Native>(ak);
    const float dr = du * x.beta[row];
    float dg = 0;
#pragma unroll
    for (int i = 0; i < D / warp; ++i) {
      const int d = i * warp + lane;
      local[w][d] = (r[i] + key[i]*u) * grad;
      local[w][D+d] = adj[i]*u - r[i]*dr;
      const float prior = adj[i] - key[i]*dr;
      dg += prior * r[i];
      adj[i] = prior * decay;
    }
    dg = sum<Native>(dg);
    if (lane == 0) {
      Native::store(dv, offset, dr);
      local[w][2*D] = dg;
      local[w][2*D+1] = du * residual;
    }
    __syncthreads();
    const auto start = ((group*count + j)*gridDim.x + blockIdx.x)*width;
    for (int d = threadIdx.x; d < width; d += threads) {
      float value = 0;
#pragma unroll
      for (int i = 0; i < tile; ++i) value += local[i][d];
      partials[start + d] = value;
    }
    __syncthreads();
  }
  if (first) {
#pragma unroll
    for (int i = 0; i < D / warp; ++i) adjoint[state_index+i*warp+lane] = adj[i];
  }
}

template<class Native, int D>
__global__ void finish(Shape s, int first, int count, const float *partials, Gradients grad) {
  constexpr int width = 2*D + 2;
  const int tiles = s.value/tile, group = blockIdx.x/count;
  const int row = (group/s.heads*s.length + first + blockIdx.x%count)*s.heads + group%s.heads;
  for (int d = threadIdx.x; d < width; d += threads) {
    float total = 0;
    for (int j = 0; j < tiles; ++j)
      total += partials[(std::size_t(blockIdx.x)*tiles + j)*width+d];
    if (d < D) Native::store(grad.dq,row*D+d,total);
    else if (d < 2*D) Native::store(grad.dk,row*D+d-D,total);
    else if (d == 2*D) grad.dg[row] = total;
    else grad.dbeta[row] = total;
  }
}

template<class Native, int D>
void submit(Shape s, Inputs x, void *out, const void *dy, Gradients grad,
            void *workspace, typename Native::Stream stream) {
  const dim3 blocks(s.value/tile, s.heads, s.batch);
  if (!dy) {
    scan<Native,D,Pass::Forward><<<blocks,threads,0,stream>>>(s,x,0,s.length,nullptr,out,nullptr);
    Native::check();
    return;
  }
  const Workspace sizes(s);
  auto *checkpoints = static_cast<float *>(workspace);
  auto *states = checkpoints + sizes.checkpoints;
  auto *partials = states + sizes.replay;
  auto *adjoint = partials + sizes.reduction;
  if (sizes.windows > 1) {
    scan<Native,D,Pass::Checkpoint><<<blocks,threads,0,stream>>>(
        s,x,0,(sizes.windows-1)*s.window,nullptr,nullptr,checkpoints);
    Native::check();
  }
  for (int segment = sizes.windows-1; segment >= 0; --segment) {
    const int first = segment*s.window;
    const int remaining = s.length-first;
    const int count = remaining < s.window ? remaining : s.window;
    const auto *prior = segment ? checkpoints + (segment-1)*sizes.state : nullptr;
    scan<Native,D,Pass::Replay><<<blocks,threads,0,stream>>>(s,x,first,count,prior,nullptr,states);
    Native::check();
    reverse_scan<Native,D><<<blocks,threads,0,stream>>>(
        s,x,dy,grad.dv,states,partials,adjoint,first,count);
    Native::check();
    finish<Native,D><<<s.batch*s.heads*count,threads,0,stream>>>(s,first,count,partials,grad);
    Native::check();
  }
}

template<class Native>
void launch(Shape s, Inputs x, void *out, const void *dy, Gradients grad,
            void *workspace, void *stream) {
  const auto fn = s.key == 64 ? submit<Native,64> : submit<Native,128>;
  fn(s,x,out,dy,grad,workspace,static_cast<typename Native::Stream>(stream));
}
} // namespace infini::ops::cuda_style::gated_delta
