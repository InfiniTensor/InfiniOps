#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#ifdef ILUVATAR_DSV4_CUINFER
#include "native/cuda/iluvatar/v4_dense.cuh"
#endif
#include "base/deepseek_v4_mhc_pre.h"
namespace infini::ops {
namespace v4_mhc {
constexpr unsigned kStreams = 4, kWidth = 24;
// Parallel form of fanglai.peng's 4x4 Sinkhorn update. Each of the
// first 16 lanes owns one cell and reads its peers in the original order.
static __device__ __forceinline__ float normalize(float x, int first, int step,
                                                  float eps) {
  constexpr unsigned mask = 0xffff;
  float sum = __shfl_sync(mask, x, first);
  sum += __shfl_sync(mask, x, first + step);
  sum += __shfl_sync(mask, x, first + 2 * step);
  sum += __shfl_sync(mask, x, first + 3 * step);
  return x * (1.f / (sum + eps));
}

static __device__ __forceinline__ float sinkhorn(float x, int i, int iters,
                                                 float eps) {
  constexpr unsigned mask = 0xffff;
  const int row = i & ~3, col = i & 3;
  float peak = fmaxf(
      fmaxf(__shfl_sync(mask, x, row), __shfl_sync(mask, x, row + 1)),
      fmaxf(__shfl_sync(mask, x, row + 2), __shfl_sync(mask, x, row + 3)));
  x = normalize(expf(x - peak), row, 1, 0.f) + eps;
  x = normalize(x, col, 4, eps);
  // Retain the iteration count and arithmetic order from the model.
  // Specialize the common 20-step case without a branch per iteration.
  if (iters == 20) {
#pragma unroll
    for (int j = 1; j < 20; ++j) {
      x = normalize(x, row, 1, eps);
      x = normalize(x, col, 4, eps);
    }
    return x;
  }
  for (int j = 1; j < iters; ++j) {
    x = normalize(x, row, 1, eps);
    x = normalize(x, col, 4, eps);
  }
  return x;
}

static __global__ void project(const __nv_bfloat16* x, const float* w, float* v,
                               int width, int outputs) {
  // Keep the original lane accumulation and pairwise reduction order.
  __shared__ float sum[256];
  const int t = threadIdx.x, j = blockIdx.x % (outputs + 1),
            r = blockIdx.x / (outputs + 1);
  const auto* input = x + r * 16384 + t;
  float a = 0;
  if (j == outputs) {
#pragma unroll 16
    for (int i = 0; i < 64; ++i) {
      float z = __bfloat162float(input[i * 256]);
      a = fmaf(z, z, a);
    }
  } else {
    const float* weight = w + j * 16384 + t;
#pragma unroll 16
    for (int i = 0; i < 64; ++i)
      a = fmaf(__bfloat162float(input[i * 256]), weight[i * 256], a);
  }
  sum[t] = a;
  __syncthreads();
  if (t < 128) sum[t] += sum[t + 128];
  __syncthreads();
  if (t < 64) sum[t] += sum[t + 64];
  __syncthreads();
  if (t < 32) {
    float z = sum[t] + sum[t + 32];
#pragma unroll
    for (int d = 16; d > 0; d /= 2) z += __shfl_down_sync(0xffffffffu, z, d);
    if (!t) v[blockIdx.x] = z;
  }
}
// Tile rows and output channels without changing per-lane summation order.
template <int R, int N>
static __global__ void project_tile(const __nv_bfloat16* x, const float* w,
                                    float* v) {
  const int t = threadIdx.x;
  const int r = blockIdx.x / (24 / N) * R;
  const int j = blockIdx.x % (24 / N) * N;
  float a[R][N] = {};
  float norm[R] = {};
// More independent loads hide latency on the low-row path. Keep the
// inner accumulation and shared-memory reduction in the original order.
#pragma unroll 16
  for (int k = 0; k < 64; ++k) {
    float weight[N];
#pragma unroll
    for (int b = 0; b < N; ++b) weight[b] = w[(j + b) * 16384 + k * 256 + t];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      float u = __bfloat162float(x[(r + i) * 16384 + k * 256 + t]);
      if (j == 0) norm[i] = fmaf(u, u, norm[i]);
#pragma unroll
      for (int b = 0; b < N; ++b) a[i][b] = fmaf(u, weight[b], a[i][b]);
    }
  }
  __shared__ float tmp[R * (N + 1)][256];
#pragma unroll
  for (int i = 0; i < R; ++i)
#pragma unroll
    for (int b = 0; b < N; ++b) tmp[i * N + b][t] = a[i][b];
  if (j == 0) {
#pragma unroll
    for (int i = 0; i < R; ++i) tmp[R * N + i][t] = norm[i];
  }
  __syncthreads();
  for (int m = t / 32; m < R * N + (j == 0 ? R : 0); m += 8) {
    int u = t % 32;
    float z =
        (tmp[m][u] + tmp[m][u + 128]) + (tmp[m][u + 64] + tmp[m][u + 192]);
    z +=
        (tmp[m][u + 32] + tmp[m][u + 160]) + (tmp[m][u + 96] + tmp[m][u + 224]);
#pragma unroll
    for (int d = 16; d > 0; d /= 2) z += __shfl_down_sync(0xffffffffu, z, d);
    if (!u) {
      if (m < R * N)
        v[(r + m / N) * 25 + j + m % N] = z;
      else
        v[(r + m - R * N) * 25 + 24] = z;
    }
  }
}

struct alignas(16) ResidualPack {
  __nv_bfloat16 x[8];
};

// cuInfer returns [16, rows, 24] partial dot products. Fold their
// reduction into the mixing block and keep the direct path's RMS tree.
template <bool Split>
static __global__ void mix(const __nv_bfloat16* x, const float* v,
                           const float* s, const float* b, float e, float m,
                           int it, __nv_bfloat16* y, float* p, float* c,
                           int hidden) {
  __shared__ float pre[4];
  int r = blockIdx.x, n = it ? 24 : 4;
  const int i = threadIdx.x;
  __shared__ float partial[256];
  __shared__ float projection[25];
  if constexpr (Split) {
    const auto* src = x + r * 16384 + i;
    float sum = 0;
#pragma unroll 64
    for (int j = 0; j < 64; ++j) {
      const float value = __bfloat162float(src[j * 256]);
      sum = fmaf(value, value, sum);
    }
    partial[i] = sum;
    __syncthreads();
    if (i < 32) {
      // Keep the original binary tree. One logical warp can read all
      // eight peers directly after the initial shared-memory barrier.
      float z = (partial[i] + partial[i + 128]) +
                (partial[i + 64] + partial[i + 192]);
      z += (partial[i + 32] + partial[i + 160]) +
           (partial[i + 96] + partial[i + 224]);
#pragma unroll
      for (int d = 16; d > 0; d /= 2) z += __shfl_down_sync(0xffffffffu, z, d);
      if (!i) projection[24] = z;
    }
    if (i >= 64 && i < 88) {
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j)
        dot += v[(j * gridDim.x + r) * 24 + (i - 64)];
      projection[i - 64] = dot;
    }
    __syncthreads();
    v = projection;
  } else {
    v += r * (n + 1);
  }
  if (i < 16) {
    const float inv = rsqrtf(v[n] / (4 * hidden) + e);
    if (i < 4) {
      pre[i] = 1.f / (1.f + expf(-s[0] * inv * v[i] - b[i])) + m;
      p[4 * r + i] =
          it ? 2.f / (1.f + expf(-s[1] * inv * v[4 + i] - b[4 + i])) : 0.f;
    }
  }
  __syncthreads();
  // Run the mixing iterations in the first warp while the other warps
  // form the residual projection. Both outputs have independent consumers.
  if (i < 16) {
    const float inv = rsqrtf(v[n] / (4 * hidden) + e);
    c[16 * r + i] =
        it ? sinkhorn(s[2] * inv * v[8 + i] + b[8 + i], i, it, m) : 0.f;
  }
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) %
      alignof(ResidualPack)) {
    for (int col = i; col < hidden; col += 256) {
      float a = 0.f;
      for (int j = 0; j < 4; ++j)
        a = fmaf(pre[j], __bfloat162float(x[(r * 4 + j) * hidden + col]), a);
      y[r * hidden + col] = __float2bfloat16_rn(a);
    }
    return;
  }
  // A TG150 warp is 64 lanes. Reserve the first warp for Sinkhorn so
  // that its loop cannot serialize any lanes of the residual projection.
  if (i < 64) return;
  const auto* src = reinterpret_cast<const ResidualPack*>(x) + r * (4 * 512);
  auto* dst = reinterpret_cast<ResidualPack*>(y) + r * 512;
  const float a0 = pre[0], a1 = pre[1], a2 = pre[2], a3 = pre[3];
  for (int col = i - 64; col < 512; col += 192) {
    const auto u = src[col], v0 = src[col + 512], t = src[col + 1024],
               z = src[col + 1536];
    ResidualPack out;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float acc = fmaf(a0, __bfloat162float(u.x[j]), 0.f);
      acc = fmaf(a1, __bfloat162float(v0.x[j]), acc);
      acc = fmaf(a2, __bfloat162float(t.x[j]), acc);
      acc = fmaf(a3, __bfloat162float(z.x[j]), acc);
      out.x[j] = __float2bfloat16_rn(acc);
    }
    dst[col] = out;
  }
}
}  // namespace v4_mhc
template <>
class Operator<DeepseekV4MhcPre, Device::Type::kIluvatar>
    : public DeepseekV4MhcPre {
 public:
  static bool supports(Tensor x, Tensor w, Tensor s, Tensor b, double e,
                       double m, int64_t it, Tensor y, Tensor p, Tensor c) {
    using namespace v4_mhc;
    if (x.ndim() != 3 || x.size(1) != kStreams || !x.size(0) || !x.size(2) ||
        x.dtype() != DataType::kBFloat16 ||
        x.device().type() != Device::Type::kIluvatar || it < 0 || it > 1000 ||
        !std::isfinite(e) || e <= 0 || !std::isfinite(m) || m <= 0)
      return false;
    const auto n = x.size(0), h = x.size(2);
    const size_t outputs = it ? kWidth : kStreams;
    if (w.shape() != Tensor::Shape{outputs, kStreams * h} ||
        s.shape() != Tensor::Shape{it ? 3u : 1u} ||
        b.shape() != Tensor::Shape{outputs} ||
        y.shape() != Tensor::Shape{n, h} ||
        p.shape() != Tensor::Shape{n, kStreams} ||
        c.shape() != Tensor::Shape{n, kStreams, kStreams} ||
        y.dtype() != x.dtype())
      return false;
    for (const auto& t : {w, s, b, p, c})
      if (t.dtype() != DataType::kFloat32) return false;
    for (const auto& t : {x, w, s, b, y, p, c})
      if (t.device() != x.device() || !t.IsContiguous()) return false;

    return n <= 65536 && h == 4096;
  }
  Operator(Tensor x, Tensor w, Tensor s, Tensor b, double e, double m,
           int64_t it, Tensor y, Tensor p, Tensor c)
      : DeepseekV4MhcPre(x, w, s, b, e, m, it, y, p, c),
        bytes_(x.size(0) * (w.size(0) + 1) * sizeof(float)) {
#ifdef ILUVATAR_DSV4_CUINFER
    // At small M, the tiled direct reduction keeps the data local.
    // The split-K path amortizes its partial matrix starting at a full warp.
    if (it && x.size(0) >= 32 && supports(x, w, s, b, e, m, it, y, p, c)) {
      bytes_ = x.size(0) * 16 * kProjections * sizeof(float);
      v4_dense::CheckStatus(cuinferCreate(&handle_));
    }
#endif
  }
#ifdef ILUVATAR_DSV4_CUINFER
  ~Operator() override {
    if (handle_) cuinferDestroy(handle_);
  }
#endif
  size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return true; }
  void operator()(Tensor x, Tensor w, Tensor s, Tensor b, double e, double m,
                  int64_t it, Tensor y, Tensor p, Tensor c) const override {
    if (!supports(x, w, s, b, e, m, it, y, p, c) || !workspace_ ||
        workspace_size_in_bytes_ < bytes_)
      throw std::invalid_argument("V4 mHC geometry");
    auto stream = static_cast<cudaStream_t>(stream_);
    auto* v = static_cast<float*>(workspace_);
    auto* in = static_cast<const __nv_bfloat16*>(x.data());
    const auto rows = x.size(0);
    const auto* weight = static_cast<const float*>(w.data());
#ifdef ILUVATAR_DSV4_CUINFER
    if (handle_) {
      // The batch stride advances one 1024-element K slice in both operands.
      // Leading dimensions remain 16384 so no weight repacking is required.
      constexpr float alpha = 1.f, beta = 0.f;
      v4_dense::CheckStatus(cuinferSetStream(handle_, stream));
      v4_dense::CheckStatus(cuinferCustomGemm(
          handle_, stream, CUINFER_POINTER_MODE_HOST, CUINFER_OP_T,
          CUINFER_OP_N, kProjections, rows, 1024, &alpha, weight, CUDA_R_32F,
          16384, 1024, in, CUDA_R_16BF, 16384, 1024, &beta, v, CUDA_R_32F,
          kProjections, rows * kProjections, 16, CUDA_R_32F, CUDA_R_32F,
          nullptr, nullptr, CUINFER_BLAS_GEMM_CUSTOM_NONE));
      v4_mhc::mix<true><<<rows, 256, 0, stream>>>(
          in, v, static_cast<const float*>(s.data()),
          static_cast<const float*>(b.data()), e, m, it,
          static_cast<__nv_bfloat16*>(y.data()), static_cast<float*>(p.data()),
          static_cast<float*>(c.data()), x.size(2));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("V4 mHC reduction failed");
      return;
    }
#endif
    // Leave the four-output classification head on
    // the direct path. Larger batches amortize the tile reduction.
    if (it && rows >= 24 && rows % 2 == 0) {
      v4_mhc::project_tile<2, 4>
          <<<rows / 2 * 6, 256, 0, stream>>>(in, weight, v);
    } else if (it && rows >= 12) {
      v4_mhc::project_tile<1, 2><<<rows * 12, 256, 0, stream>>>(in, weight, v);
    } else if (it) {
      // A single output per block keeps enough CTAs even on short batches.
      // The first output block also reduces the row's squared norm.
      v4_mhc::project_tile<1, 1><<<rows * 24, 256, 0, stream>>>(in, weight, v);
    } else {
      v4_mhc::project<<<rows*(w.size(0) + 1), 256, 0, stream>>>(
          in, weight, v, 4 * x.size(2), w.size(0));
    }
    v4_mhc::mix<false><<<x.size(0), 256, 0, stream>>>(
        in, v, static_cast<const float*>(s.data()),
        static_cast<const float*>(b.data()), e, m, it,
        static_cast<__nv_bfloat16*>(y.data()), static_cast<float*>(p.data()),
        static_cast<float*>(c.data()), x.size(2));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("V4 mHC launch failed");
  }

 private:
#ifdef ILUVATAR_DSV4_CUINFER
  static constexpr int kProjections = 24;
  cuinferHandle_t handle_{};
#endif
  size_t bytes_;
};
}  // namespace infini::ops
