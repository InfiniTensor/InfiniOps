#ifndef INFINI_OPS_MOORE_TOPK_SOFTMAX_KERNEL_H_
#define INFINI_OPS_MOORE_TOPK_SOFTMAX_KERNEL_H_

#include <utility>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/topk_softmax/kernel.h"

namespace infini::ops {
// One warp per token. Keep four candidates per lane and break ties by ID.
namespace moore_router {
template <class T>
__global__ void Select128(const T* logits, float* scores, int* ids,
                          int* permutation, int tokens) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= tokens) return;
  const int lane = threadIdx.x % 32;
  float v[4], best = -INFINITY;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = Caster<Device::Type::kMoore>::template Cast<float>(
        logits[row * 128 + lane + j * 32]);
    best = fmaxf(best, v[j]);
  }
#pragma unroll
  for (int d = 16; d; d /= 2)
    best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, d));
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = expf(v[j] - best);
    sum += v[j];
  }
#pragma unroll
  for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = isfinite(sum) ? v[j] / sum : 0.f;

  float mass = 0, mine = 0;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float val = -1.f;
    int index = 128;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (v[j] > val) {
        val = v[j];
        index = lane + 32 * j;
      }
    }
#pragma unroll
    for (int d = 16; d; d /= 2) {
      float other = __shfl_xor_sync(0xffffffff, val, d);
      int id = __shfl_xor_sync(0xffffffff, index, d);
      if (other > val || (other == val && id < index)) {
        index = id;
        val = other;
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + j * 32 == index) v[j] = -1.f;
    if (lane == r) {
      ids[row * 8 + r] = index;
      permutation[row * 8 + r] = r * tokens + row;
      mine = val;
    }
    mass += val;
  }
  if (lane < 8) scores[row * 8 + lane] = mass > 0.f ? mine / mass : mine;
}

// On small batches assign one CTA per token. Rank four candidates
// per warp against the entire row, using the expert ID to break ties.
// Preserve the original softmax and selected mass reduction orders.
template <class T>
__global__ void RankDecode(const T* logits, float* scores, int* ids,
                           int* permutation, int tokens) {
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  __shared__ float probs[128], chosen[8];
  if (t < 32) {
    const int lane = t;
    float v[4], best = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = Caster<Device::Type::kMoore>::template Cast<float>(
          logits[row * 128 + lane + j * 32]);
      best = fmaxf(best, v[j]);
    }
#pragma unroll
    for (int d = 16; d; d /= 2)
      best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, d));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = expf(v[j] - best);
      sum += v[j];
    }
#pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = isfinite(sum) ? v[j] / sum : 0.f;

#pragma unroll
    for (int i = 0; i < 4; i++) probs[lane + 32 * i] = v[i];
  }
  __syncthreads();
  const int lane = t % 32;
  const int warp = t / 32;
  float other[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) other[j] = probs[lane + j * 32];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int who = warp * 4 + i;
    const float me = probs[who];
    int above = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      bool higher = other[j] > me || (other[j] == me && lane + j * 32 < who);
      above += __popc(__ballot_sync(0xffffffff, higher));
    }
    if (!lane && above < 8) {
      ids[row * 8 + above] = who;
      permutation[row * 8 + above] = above * tokens + row;
      chosen[above] = me;
    }
  }
  __syncthreads();
  if (t < 8) {
    float mass = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) mass += chosen[i];
    scores[row * 8 + t] = mass > 0 ? chosen[t] / mass : chosen[t];
  }
}
}  // namespace moore_router

template <>
class Operator<TopkSoftmax, Device::Type::kMoore, 0>
    : public CudaTopkSoftmax<Runtime<Device::Type::kMoore>> {
 public:
  void operator()(const Tensor x, std::optional<Tensor> bias,
                  std::optional<Tensor> pad, bool norm, Tensor scores,
                  Tensor ids, Tensor permutation) const override {
    using Base = CudaTopkSoftmax<Runtime<Device::Type::kMoore>>;
    if (num_experts_ != 128 || topk_ != 8 || !num_tokens_ || !norm || bias ||
        pad || index_dtype_ != DataType::kInt32 ||
        input_dtype_ != DataType::kBFloat16) {
      return Base::operator()(x, bias, pad, norm, scores, ids, permutation);
    }
    ValidateCallMetadata(x, bias, pad, norm, scores, ids, permutation);
    if (num_tokens_ <= 32) {
      moore_router::RankDecode<<<num_tokens_, 1024, 0,
                                 static_cast<musaStream_t>(stream_)>>>(
          static_cast<const __mt_bfloat16*>(x.data()),
          static_cast<float*>(scores.data()), static_cast<int*>(ids.data()),
          static_cast<int*>(permutation.data()), num_tokens_);
      return;
    }
    moore_router::Select128<<<(num_tokens_ + 3) / 4, 128, 0,
                              static_cast<musaStream_t>(stream_)>>>(
        static_cast<const __mt_bfloat16*>(x.data()),
        static_cast<float*>(scores.data()), static_cast<int*>(ids.data()),
        static_cast<int*>(permutation.data()), num_tokens_);
  }
  bool capture_safe() const override { return true; }
  using CudaTopkSoftmax<Runtime<Device::Type::kMoore>>::CudaTopkSoftmax;
};

}  // namespace infini::ops

#endif
