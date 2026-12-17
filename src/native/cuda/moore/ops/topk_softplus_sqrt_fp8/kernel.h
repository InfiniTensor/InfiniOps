// Adapted from MooreThreads/vllm-musa bcf809f97acc40abb5d23b79b3bae0e1ea33259b,
// csrc/musa/moe/deepseek_v4_topk_softplus_sqrt_fp8.mu. Apache-2.0: LICENSE.
// Warp routing and selected-only hash scoring adapted from InfiniCore
// f16d6bb0fcc244cc4b393004551c318f62331d79, deepseek_v4_biased_topk/kernel
// and deepseek_v4_hash_topk/kernel_sglang. MIT: LICENSES/InfiniCore-MIT.txt.
#ifndef INFINI_OPS_MOORE_TOPK_SOFTPLUS_SQRT_FP8_KERNEL_H_
#define INFINI_OPS_MOORE_TOPK_SOFTPLUS_SQRT_FP8_KERNEL_H_

#include <musa_runtime.h>

#include "base/topk_softplus_sqrt_fp8.h"
#include "decode.cuh"

namespace infini::ops {
namespace moore_topk_softplus_sqrt_fp8_detail {
__global__ void Route256Decode(const float* logits, const float* bias,
                               float scale, float* weights, int32_t* indices) {
  DecodeRow(logits, bias, scale, weights, indices);
}

__global__ void Route256(const float* logits, const float* bias, size_t tokens,
                         float scale, float* weights, int32_t* indices) {
  const int lane = threadIdx.x & 31;
  const size_t token = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (token >= tokens) return;

  float scores[8];
  float choices[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int expert = lane + i * 32;
    scores[i] = Score(logits[token * 256 + expert]);
    choices[i] = scores[i] + (bias ? bias[expert] : 0.0f);
  }

  float total = 0;
  float selected_score = 0;
  int selected_id = 0;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    float best = -INFINITY;
    float score = 0;
    int id = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int expert = lane + i * 32;
      if (choices[i] > best ||
          (choices[i] == best && (id < 0 || expert < id))) {
        best = choices[i];
        id = expert;
        score = scores[i];
      }
    }
#pragma unroll
    for (int offset = 16; offset; offset /= 2) {
      const float other = __shfl_xor_sync(0xffffffff, best, offset);
      const int other_id = __shfl_xor_sync(0xffffffff, id, offset);
      if (other > best || (other == best && other_id < id)) {
        best = other;
        id = other_id;
      }
    }
    score = __shfl_sync(0xffffffff, score, id & 31);
    total += score;
    if (lane == k) {
      selected_score = score;
      selected_id = id;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (lane + i * 32 == id) choices[i] = -INFINITY;
  }
  if (lane < 6) {
    weights[token * 6 + lane] = (selected_score / total) * scale;
    indices[token * 6 + lane] = selected_id;
  }
}

__global__ void RouteHash6(const float* logits, const int64_t* input_ids,
                           const int64_t* table, size_t tokens, int experts,
                           float scale, float* weights, int32_t* indices) {
  const int lane = threadIdx.x & 31;
  const size_t token = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (token >= tokens) return;

  int id = 0;
  float score = 0;
  if (lane < 6) {
    id = table[input_ids[token] * 6 + lane];
    score = Score(logits[token * experts + id]);
  }
  float total = 0;
#pragma unroll
  for (int k = 0; k < 6; ++k) total += __shfl_sync(0xffffffff, score, k);
  if (lane < 6) {
    weights[token * 6 + lane] = (score / total) * scale;
    indices[token * 6 + lane] = id;
  }
}

__global__ void Route(const float* logits, const float* bias,
                      const int64_t* input_ids, const int64_t* table,
                      int experts, int topk, float scale, float* weights,
                      int32_t* indices) {
  const size_t token = blockIdx.x;
  const int tid = threadIdx.x;
  extern __shared__ float shared[];
  float* scores = shared;
  float* choices = scores + experts;
  float* values = choices + experts;
  auto* ids = reinterpret_cast<int32_t*>(values + blockDim.x);
  for (int e = tid; e < experts; e += blockDim.x) {
    const float x = logits[token * experts + e];
    scores[e] = Score(x);
    choices[e] = scores[e] + (bias ? bias[e] : 0.0f);
  }
  __syncthreads();
  float total = 0;
  for (int k = 0; k < topk; ++k) {
    if (!table) {
      float best = -INFINITY;
      int id = -1;
      for (int e = tid; e < experts; e += blockDim.x)
        if (choices[e] > best || (choices[e] == best && (id < 0 || e < id))) {
          best = choices[e];
          id = e;
        }
      values[tid] = best;
      ids[tid] = id;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (tid < stride && ids[tid + stride] >= 0 &&
            (values[tid + stride] > values[tid] ||
             (values[tid + stride] == values[tid] &&
              (ids[tid] < 0 || ids[tid + stride] < ids[tid])))) {
          values[tid] = values[tid + stride];
          ids[tid] = ids[tid + stride];
        }
        __syncthreads();
      }
    }
    if (tid == 0) {
      const int e = table ? table[input_ids[token] * topk + k] : ids[0];
      indices[token * topk + k] = e;
      weights[token * topk + k] = scores[e];
      total += scores[e];
      if (!table) choices[e] = -INFINITY;
    }
    __syncthreads();
  }
  if (tid == 0)
    for (int k = 0; k < topk; ++k)
      weights[token * topk + k] = (weights[token * topk + k] / total) * scale;
}
}  // namespace moore_topk_softplus_sqrt_fp8_detail

template <>
class Operator<TopkSoftplusSqrtFp8, Device::Type::kMoore>
    : public TopkSoftplusSqrtFp8 {
 public:
  static bool supports(const Tensor logits, const std::optional<Tensor> bias,
                       const std::optional<Tensor> input_ids,
                       const std::optional<Tensor> table, const float,
                       const Tensor weights, const Tensor indices) {
    if (logits.dtype() != DataType::kFloat32 ||
        weights.dtype() != DataType::kFloat32 ||
        indices.dtype() != DataType::kInt32 || logits.ndim() != 2 ||
        weights.ndim() != 2 || !logits.size(1) || logits.size(1) > 1024 ||
        weights.size(1) > 64)
      return false;
    for (const auto tensor : {logits, weights, indices})
      if (tensor.numel() && !tensor.IsContiguous()) return false;
    if (bias && (bias->dtype() != DataType::kFloat32 || !bias->IsContiguous()))
      return false;
    if (table.has_value() != input_ids.has_value()) return false;
    return !table ||
           (table->dtype() == DataType::kInt64 && table->IsContiguous() &&
            input_ids->dtype() == DataType::kInt64 &&
            (!input_ids->numel() || input_ids->IsContiguous()));
  }

  bool capture_safe() const override { return true; }

  Operator(const Tensor logits, const std::optional<Tensor> bias,
           const std::optional<Tensor> input_ids,
           const std::optional<Tensor> table, const float scale, Tensor weights,
           Tensor indices)
      : TopkSoftplusSqrtFp8(logits, bias, input_ids, table, scale, weights,
                         indices) {
    assert(supports(logits, bias, input_ids, table, scale, weights, indices));
  }

  void operator()(const Tensor logits, const std::optional<Tensor> bias,
                  const std::optional<Tensor> input_ids,
                  const std::optional<Tensor> table, const float scale,
                  Tensor weights, Tensor indices) const override {
    if (!logits.size(0)) return;
    if (!table && logits.size(1) == 256 && weights.size(1) == 6 &&
        logits.size(0) < 128) {
      moore_topk_softplus_sqrt_fp8_detail::Route256Decode<<<
          logits.size(0), 256, 0, static_cast<musaStream_t>(stream_)>>>(
          static_cast<const float*>(logits.data()),
          bias ? static_cast<const float*>(bias->data()) : nullptr, scale,
          static_cast<float*>(weights.data()),
          static_cast<int32_t*>(indices.data()));
    } else if (weights.size(1) == 6 &&
               (table || (logits.size(1) == 256 && logits.size(0) >= 128))) {
      const int threads = logits.size(0) <= 16 ? 32 : 128;
      const int warps = threads / 32;
      const auto blocks = (logits.size(0) + warps - 1) / warps;
      if (table) {
        moore_topk_softplus_sqrt_fp8_detail::RouteHash6<<<
            blocks, threads, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const float*>(logits.data()),
            static_cast<const int64_t*>(input_ids->data()),
            static_cast<const int64_t*>(table->data()), logits.size(0),
            logits.size(1), scale, static_cast<float*>(weights.data()),
            static_cast<int32_t*>(indices.data()));
      } else {
        moore_topk_softplus_sqrt_fp8_detail::Route256<<<
            blocks, threads, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const float*>(logits.data()),
            bias ? static_cast<const float*>(bias->data()) : nullptr,
            logits.size(0), scale, static_cast<float*>(weights.data()),
            static_cast<int32_t*>(indices.data()));
      }
    } else {
      constexpr int threads = 256;
      const auto shared = (2 * logits.size(1) + 2 * threads) * sizeof(float);
      moore_topk_softplus_sqrt_fp8_detail::
          Route<<<logits.size(0), threads, shared,
                  static_cast<musaStream_t>(stream_)>>>(
              static_cast<const float*>(logits.data()),
              bias ? static_cast<const float*>(bias->data()) : nullptr,
              input_ids ? static_cast<const int64_t*>(input_ids->data())
                        : nullptr,
              table ? static_cast<const int64_t*>(table->data()) : nullptr,
              logits.size(1), weights.size(1), scale,
              static_cast<float*>(weights.data()),
              static_cast<int32_t*>(indices.data()));
    }
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore TopkSoftplusSqrtFp8 launch failed.");
  }
};
}  // namespace infini::ops
#endif
