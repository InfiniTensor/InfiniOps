#pragma once
#include <cuda_runtime.h>

#include <cmath>

#include "base/deepseek_v4_route.h"
namespace infini::ops {
namespace ilu_route {
// Contiguous expert groups let the lowest matching lane resolve ties.
// A warp-wide max and a ballot avoid carrying indices through the reduction.
static __global__ void RouteWarp(const float* logits, const float* bias, int k,
                                 float scale, float* weights, int64_t* ids) {
  const int lane = threadIdx.x;
  const size_t row = blockIdx.x;
  float scores[8], values[8];
  __shared__ float selected[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int expert = lane * 8 + j;
    const float x = logits[row * 256 + expert];
    const float raw = sqrtf(fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))));
    values[j] = raw;
    const float score = raw + (bias ? bias[expert] : 0.f);
    scores[j] = isnan(score) ? -INFINITY : score;
  }
  for (int i = 0; i < k; ++i) {
    float rank =
        fmaxf(fmaxf(fmaxf(scores[0], scores[1]), fmaxf(scores[2], scores[3])),
              fmaxf(fmaxf(scores[4], scores[5]), fmaxf(scores[6], scores[7])));
    const float local = rank;
    int mask = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) mask |= int(scores[j] == local) << j;
#pragma unroll
    for (int d = 16; d; d >>= 1)
      rank = fmaxf(rank, __shfl_xor_sync(0xffffffffu, rank, d, 32));
    const unsigned matches = __ballot_sync(0xffffffffu, rank == local);
    const int first = __ffs(matches) - 1;
    const int offset = __ffs(mask) - 1;
    float raw = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (offset == j) raw = values[j];
      if (lane == first && offset == j) scores[j] = -INFINITY;
    }
    if (lane == first) {
      ids[row * k + i] = lane * 8 + offset;
      selected[i] = raw;
    }
  }
  __syncthreads();
  if (lane < k) {
    float sum = 0.f;
    for (int j = 0; j < k; ++j) sum += selected[j];
    weights[row * k + lane] = selected[lane] * scale / fmaxf(sum, 1e-20f);
  }
}

template <class ID>
static __global__ void route(const float* logits, const float* bias,
                             const ID* tokens, const int64_t* hash,
                             size_t vocab, size_t experts, int k, float scale,
                             float* weights, int64_t* ids) {
  const int t = threadIdx.x;
  const size_t row = blockIdx.x;
  __shared__ float rank[256], value[256];
  __shared__ int index[256];
  __shared__ float selected[8];
  const float x = t < experts ? logits[row * experts + t] : 0.f;
  const float raw = sqrtf(fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))));
  value[t] = raw;
  float score = t < experts ? raw + (bias ? bias[t] : 0.f) : -INFINITY;
  __syncthreads();
  for (int i = 0; i < k; ++i) {
    int pick;
    if (tokens) {
      const auto tok = static_cast<size_t>(tokens[row]);
      pick = tok < vocab ? int(hash[tok * k + i]) : -1;
    } else {
      rank[t] = score;
      index[t] = t;
      __syncthreads();
      for (int d = 128; d; d /= 2) {
        if (t < d && (rank[t + d] > rank[t] ||
                      (rank[t + d] == rank[t] && index[t + d] < index[t]))) {
          rank[t] = rank[t + d];
          index[t] = index[t + d];
        }
        __syncthreads();
      }
      pick = index[0];
      if (t == pick) score = -INFINITY;
      __syncthreads();
    }
    if (!t) {
      ids[row * k + i] = pick;
      selected[i] = static_cast<size_t>(pick) < experts ? value[pick] : 0.f;
    }
  }
  __syncthreads();
  if (t < k) {
    float sum = 0.f;
    for (int j = 0; j < k; ++j) sum += selected[j];
    weights[row * k + t] = selected[t] * scale / fmaxf(sum, 1e-20f);
  }
}
}  // namespace ilu_route
template <>
class Operator<DeepseekV4Route, Device::Type::kIluvatar>
    : public DeepseekV4Route {
 public:
  using Opt = std::optional<Tensor>;
  using DeepseekV4Route::DeepseekV4Route;
  bool capture_safe() const override { return true; }
  static bool supports(Tensor x, Opt b, Opt t, Opt h, double s, Tensor w,
                       Tensor i) {
    if (x.ndim() != 2 || x.size(1) > 256 || x.size(0) > 2147483647 ||
        !x.size(0) || !x.size(1) || w.ndim() != 2 || w.size(1) > 8 ||
        w.size(0) != x.size(0) || !w.size(1) || w.size(1) > x.size(1) ||
        w.shape() != i.shape() || x.dtype() != DataType::kFloat32 ||
        w.dtype() != DataType::kFloat32 || i.dtype() != DataType::kInt64 ||
        x.device().type() != Device::Type::kIluvatar || !std::isfinite(s) ||
        s <= 0 || bool(t) != bool(h) || (t && b))
      return false;
    if (b && (b->shape() != Tensor::Shape{x.size(1)} ||
              b->dtype() != DataType::kFloat32))
      return false;
    if (t &&
        (t->shape() != Tensor::Shape{x.size(0)} ||
         (t->dtype() != DataType::kInt32 && t->dtype() != DataType::kInt64) ||
         h->ndim() != 2 || !h->size(0) || h->size(1) != w.size(1) ||
         h->dtype() != DataType::kInt64))
      return false;
    for (const auto& a : {x, w, i})
      if (a.device() != x.device() || !a.IsContiguous()) return false;
    for (const auto& a : {b, t, h})
      if (a && (a->device() != x.device() || !a->IsContiguous())) return false;
    return true;
  }

  void operator()(Tensor x, Opt b, Opt t, Opt h, double s, Tensor w,
                  Tensor i) const override {
    if (!supports(x, b, t, h, s, w, i))
      throw std::invalid_argument("invalid V4 routing shape");
    if (!t && x.size(1) == 256) {
      ilu_route::
          RouteWarp<<<x.size(0), 32, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const float*>(x.data()),
              b ? static_cast<const float*>(b->data()) : nullptr, w.size(1),
              float(s), static_cast<float*>(w.data()),
              static_cast<int64_t*>(i.data()));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("V4 warp routing launch failed");
      return;
    }
    auto run = [&](auto id) {
      using T = decltype(id);
      ilu_route::
          route<<<x.size(0), 256, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const float*>(x.data()),
              b ? static_cast<const float*>(b->data()) : nullptr,
              t ? static_cast<const T*>(t->data()) : nullptr,
              h ? static_cast<const int64_t*>(h->data()) : nullptr,
              h ? h->size(0) : 0, x.size(1), w.size(1), float(s),
              static_cast<float*>(w.data()), static_cast<int64_t*>(i.data()));
    };
    if (t && t->dtype() == DataType::kInt32)
      run(int32_t{});
    else
      run(int64_t{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("V4 routing launch failed");
  }
};
}  // namespace infini::ops
