#ifndef INFINI_OPS_MARS_TOPK_SOFTMAX_KERNEL_H_
#define INFINI_OPS_MARS_TOPK_SOFTMAX_KERNEL_H_

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/topk_softmax/kernel.h"

namespace infini::ops::mars_topk_softmax_detail {

// Order-preserving IEEE-754 BF16 -> uint32 key with tie-breaking by lowest
// expert index (`0xFFFFu - idx`). Normalizes -0.0 to +0.0 and maps NaN to -inf
// so max(key_a, key_b) matches CudaTopkSoftmax IsBetter() identically.
__device__ __forceinline__ std::uint32_t PackBf16Key(std::uint16_t bits,
                                                     int idx) {
  bits = (bits == 0x8000u) ? 0u : bits;
  bits = ((bits & 0x7FFFu) > 0x7F80u) ? 0xFF80u : bits;
  const std::uint32_t ord =
      (bits & 0x8000u) ? ((~static_cast<std::uint32_t>(bits)) & 0xFFFFu)
                       : (static_cast<std::uint32_t>(bits) | 0x8000u);
  return (ord << 16) | (0xFFFFu - static_cast<std::uint32_t>(idx));
}

__device__ __forceinline__ float UnpackBf16FromKey(std::uint32_t key) {
  const std::uint32_t ord = key >> 16;
  const std::uint32_t bits =
      (ord & 0x8000u) ? (ord & 0x7FFFu) : ((~ord) & 0xFFFFu);
  return __uint_as_float(bits << 16);
}

__device__ __forceinline__ std::uint32_t Wave64MaxU32(std::uint32_t v) {
  v = max(v, __shfl_xor_sync(UINT64_MAX, v, 32, 64));
  v = max(v, __shfl_xor_sync(UINT64_MAX, v, 16, 64));
  v = max(v, __shfl_xor_sync(UINT64_MAX, v, 8, 64));
  v = max(v, __shfl_xor_sync(UINT64_MAX, v, 4, 64));
  v = max(v, __shfl_xor_sync(UINT64_MAX, v, 2, 64));
  v = max(v, __shfl_xor_sync(UINT64_MAX, v, 1, 64));
  return v;
}

__device__ __forceinline__ float Wave64Sum(float v) {
  v += __shfl_xor_sync(UINT64_MAX, v, 32, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 16, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 8, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 4, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 2, 64);
  v += __shfl_xor_sync(UINT64_MAX, v, 1, 64);
  return v;
}

__device__ __forceinline__ float Wave64MaxF32(float v) {
  v = fmaxf(v, __shfl_xor_sync(UINT64_MAX, v, 32, 64));
  v = fmaxf(v, __shfl_xor_sync(UINT64_MAX, v, 16, 64));
  v = fmaxf(v, __shfl_xor_sync(UINT64_MAX, v, 8, 64));
  v = fmaxf(v, __shfl_xor_sync(UINT64_MAX, v, 4, 64));
  v = fmaxf(v, __shfl_xor_sync(UINT64_MAX, v, 2, 64));
  v = fmaxf(v, __shfl_xor_sync(UINT64_MAX, v, 1, 64));
  return v;
}

__device__ __forceinline__ bool IsBetterF32(float v, int idx, float bv,
                                            int bidx) {
  if (idx < 0) return false;
  if (bidx < 0) return true;
  return v > bv || (v == bv && idx < bidx);
}

__device__ __forceinline__ void Wave64BestF32(float& v, int& idx) {
#pragma unroll
  for (int delta = 32; delta >= 1; delta >>= 1) {
    const float ov = __shfl_xor_sync(UINT64_MAX, v, delta, 64);
    const int oidx = __shfl_xor_sync(UINT64_MAX, idx, delta, 64);
    if (IsBetterF32(ov, oidx, v, idx)) {
      v = ov;
      idx = oidx;
    }
  }
}

// Ultra-lean specialized E <= 128, K = 8, !is_padding kernel (exact match for
// Gemma 4 26B-A4B): zero branches, zero unused k2/k3 registers (~5.0 us/call).
template <typename Index>
__global__ void PackedU32TopkSoftmax128K8NoPadKernel(
    const std::uint16_t* __restrict__ gating_output,
    float* __restrict__ topk_weights, Index* __restrict__ topk_indices,
    std::int32_t* __restrict__ token_expert_indices, std::int32_t num_tokens,
    std::int32_t num_experts) {
  const int token = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const std::uint16_t* row =
      gating_output + static_cast<std::int64_t>(token) * num_experts;

  std::uint32_t k0 = (lane < num_experts) ? PackBf16Key(row[lane], lane) : 0u;
  std::uint32_t k1 =
      (lane + 64 < num_experts) ? PackBf16Key(row[lane + 64], lane + 64) : 0u;

  std::uint32_t my_key = 0u;
  std::uint32_t max_key = 0u;
#pragma unroll
  for (int rank = 0; rank < 8; ++rank) {
    const std::uint32_t best = Wave64MaxU32(max(k0, k1));
    if (rank == 0) max_key = best;
    if (lane == rank) my_key = best;
    if (k0 == best) {
      k0 = 0u;
    } else if (k1 == best) {
      k1 = 0u;
    }
  }

  float my_w =
      (lane < 8) ? expf(UnpackBf16FromKey(my_key) - UnpackBf16FromKey(max_key))
                 : 0.0f;
  float sum = my_w;
  sum += __shfl_xor_sync(UINT64_MAX, sum, 4, 64);
  sum += __shfl_xor_sync(UINT64_MAX, sum, 2, 64);
  sum += __shfl_xor_sync(UINT64_MAX, sum, 1, 64);
  if (lane < 8) {
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    const std::int64_t out_off = static_cast<std::int64_t>(token) * 8 + lane;
    topk_weights[out_off] = my_w * inv;
    topk_indices[out_off] = static_cast<Index>(0xFFFFu - (my_key & 0xFFFFu));
    token_expert_indices[out_off] = lane * num_tokens + token;
  }
}

// Single-Wave64 zero-__syncthreads(), zero-shared-memory monotonic BF16
// TopkSoftmax for !bias && renormalize && softcap == 0 && min_sum == 0:
// Selects top-k directly on order-preserving packed uint32 keys (1 shuffle + 1
// max per reduction step), then computes only top-k parallel expf()s.
template <int kChunks, int kStaticTopK, typename Index>
__global__ void PackedU32TopkSoftmaxBf16Kernel(
    const std::uint16_t* __restrict__ gating_output,
    const std::uint8_t* __restrict__ is_padding,
    float* __restrict__ topk_weights, Index* __restrict__ topk_indices,
    std::int32_t* __restrict__ token_expert_indices, std::int32_t num_tokens,
    std::int32_t num_experts, std::int32_t runtime_topk) {
  const int token = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int topk = (kStaticTopK > 0) ? kStaticTopK : runtime_topk;
  const std::uint16_t* row =
      gating_output + static_cast<std::int64_t>(token) * num_experts;

  std::uint32_t k0 = (lane < num_experts) ? PackBf16Key(row[lane], lane) : 0u;
  std::uint32_t k1 = (kChunks >= 2 && lane + 64 < num_experts)
                         ? PackBf16Key(row[lane + 64], lane + 64)
                         : 0u;
  std::uint32_t k2 = (kChunks >= 3 && lane + 128 < num_experts)
                         ? PackBf16Key(row[lane + 128], lane + 128)
                         : 0u;
  std::uint32_t k3 = (kChunks >= 4 && lane + 192 < num_experts)
                         ? PackBf16Key(row[lane + 192], lane + 192)
                         : 0u;

  std::uint32_t my_key = 0u;
  std::uint32_t max_key = 0u;

  auto step_select = [&](int rank) {
    std::uint32_t best = k0;
    if constexpr (kChunks >= 2) best = max(best, k1);
    if constexpr (kChunks >= 3) best = max(best, k2);
    if constexpr (kChunks >= 4) best = max(best, k3);
    best = Wave64MaxU32(best);
    if (rank == 0) max_key = best;
    if (lane == rank) my_key = best;
    if (k0 == best) {
      k0 = 0u;
    } else if (kChunks >= 2 && k1 == best) {
      k1 = 0u;
    } else if (kChunks >= 3 && k2 == best) {
      k2 = 0u;
    } else if (kChunks >= 4 && k3 == best) {
      k3 = 0u;
    }
  };

  if constexpr (kStaticTopK > 0) {
#pragma unroll
    for (int rank = 0; rank < kStaticTopK; ++rank) {
      step_select(rank);
    }
  } else {
    for (int rank = 0; rank < topk; ++rank) {
      step_select(rank);
    }
  }

  const float max_v = UnpackBf16FromKey(max_key);
  float my_w = (lane < topk) ? expf(UnpackBf16FromKey(my_key) - max_v) : 0.0f;
  if (!isfinite(my_w)) my_w = 0.0f;

  float sum = my_w;
  if constexpr (kStaticTopK > 0 && kStaticTopK <= 8) {
    sum += __shfl_xor_sync(UINT64_MAX, sum, 4, 64);
    sum += __shfl_xor_sync(UINT64_MAX, sum, 2, 64);
    sum += __shfl_xor_sync(UINT64_MAX, sum, 1, 64);
  } else {
    sum = Wave64Sum(sum);
  }

  if (lane < topk) {
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    const bool padding = is_padding && is_padding[token] != 0;
    const std::int64_t out_off = static_cast<std::int64_t>(token) * topk + lane;
    const int idx = static_cast<int>(0xFFFFu - (my_key & 0xFFFFu));
    topk_weights[out_off] = my_w * inv;
    topk_indices[out_off] =
        padding ? static_cast<Index>(-1) : static_cast<Index>(idx);
    token_expert_indices[out_off] = lane * num_tokens + token;
  }
}

// Single-Wave64 zero-__syncthreads() general TopkSoftmax for E <= 256, K <= 64
// (handles FP32/FP16, optional bias, and !renormalize in registers).
template <int kChunks, typename Input, typename Index>
__global__ void Wave64TopkSoftmaxGeneralKernel(
    const Input* __restrict__ gating_output, const float* __restrict__ bias,
    const std::uint8_t* __restrict__ is_padding,
    float* __restrict__ topk_weights, Index* __restrict__ topk_indices,
    std::int32_t* __restrict__ token_expert_indices, std::int32_t num_tokens,
    std::int32_t num_experts, std::int32_t topk, bool renormalize) {
  const int token = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const Input* row =
      gating_output + static_cast<std::int64_t>(token) * num_experts;

  float x0 = (lane < num_experts)
                 ? Caster<Device::Type::kMars>::template Cast<float>(row[lane])
                 : -FLT_MAX;
  float x1 =
      (kChunks >= 2 && lane + 64 < num_experts)
          ? Caster<Device::Type::kMars>::template Cast<float>(row[lane + 64])
          : -FLT_MAX;
  float x2 =
      (kChunks >= 3 && lane + 128 < num_experts)
          ? Caster<Device::Type::kMars>::template Cast<float>(row[lane + 128])
          : -FLT_MAX;
  float x3 =
      (kChunks >= 4 && lane + 192 < num_experts)
          ? Caster<Device::Type::kMars>::template Cast<float>(row[lane + 192])
          : -FLT_MAX;

  float lmax = x0;
  if constexpr (kChunks >= 2) lmax = fmaxf(lmax, x1);
  if constexpr (kChunks >= 3) lmax = fmaxf(lmax, x2);
  if constexpr (kChunks >= 4) lmax = fmaxf(lmax, x3);
  const float row_max = Wave64MaxF32(lmax);

  float p0 = (lane < num_experts) ? expf(x0 - row_max) : 0.0f;
  float p1 =
      (kChunks >= 2 && lane + 64 < num_experts) ? expf(x1 - row_max) : 0.0f;
  float p2 =
      (kChunks >= 3 && lane + 128 < num_experts) ? expf(x2 - row_max) : 0.0f;
  float p3 =
      (kChunks >= 4 && lane + 192 < num_experts) ? expf(x3 - row_max) : 0.0f;
  const float row_sum = Wave64Sum((p0 + p1) + (p2 + p3));

  auto to_prob = [&](float p, bool valid) {
    if (!valid) return 0.0f;
    float s = p / row_sum;
    return isfinite(s) ? s : 0.0f;
  };
  p0 = to_prob(p0, lane < num_experts);
  p1 = to_prob(p1, kChunks >= 2 && lane + 64 < num_experts);
  p2 = to_prob(p2, kChunks >= 3 && lane + 128 < num_experts);
  p3 = to_prob(p3, kChunks >= 4 && lane + 192 < num_experts);

  float s0 =
      (lane < num_experts) ? (p0 + (bias ? bias[lane] : 0.0f)) : -FLT_MAX;
  float s1 = (kChunks >= 2 && lane + 64 < num_experts)
                 ? (p1 + (bias ? bias[lane + 64] : 0.0f))
                 : -FLT_MAX;
  float s2 = (kChunks >= 3 && lane + 128 < num_experts)
                 ? (p2 + (bias ? bias[lane + 128] : 0.0f))
                 : -FLT_MAX;
  float s3 = (kChunks >= 4 && lane + 192 < num_experts)
                 ? (p3 + (bias ? bias[lane + 192] : 0.0f))
                 : -FLT_MAX;

  int i0 = (lane < num_experts) ? lane : -1;
  int i1 = (kChunks >= 2 && lane + 64 < num_experts) ? (lane + 64) : -1;
  int i2 = (kChunks >= 3 && lane + 128 < num_experts) ? (lane + 128) : -1;
  int i3 = (kChunks >= 4 && lane + 192 < num_experts) ? (lane + 192) : -1;

  float my_w = 0.0f;
  int my_idx = -1;

  for (int rank = 0; rank < topk; ++rank) {
    float bv = s0;
    int bi = i0;
    if constexpr (kChunks >= 2) {
      if (IsBetterF32(s1, i1, bv, bi)) {
        bv = s1;
        bi = i1;
      }
    }
    if constexpr (kChunks >= 3) {
      if (IsBetterF32(s2, i2, bv, bi)) {
        bv = s2;
        bi = i2;
      }
    }
    if constexpr (kChunks >= 4) {
      if (IsBetterF32(s3, i3, bv, bi)) {
        bv = s3;
        bi = i3;
      }
    }
    Wave64BestF32(bv, bi);

    const int owner_lane = bi & 63;
    float owner_prob = 0.0f;
    if (bi == i0) {
      owner_prob = p0;
      s0 = -FLT_MAX;
      i0 = -1;
    } else if (kChunks >= 2 && bi == i1) {
      owner_prob = p1;
      s1 = -FLT_MAX;
      i1 = -1;
    } else if (kChunks >= 3 && bi == i2) {
      owner_prob = p2;
      s2 = -FLT_MAX;
      i2 = -1;
    } else if (kChunks >= 4 && bi == i3) {
      owner_prob = p3;
      s3 = -FLT_MAX;
      i3 = -1;
    }
    const float w_selected =
        __shfl_sync(UINT64_MAX, owner_prob, owner_lane, 64);
    if (lane == rank) {
      my_w = w_selected;
      my_idx = bi;
    }
  }

  const float selected_sum = Wave64Sum(lane < topk ? my_w : 0.0f);
  if (lane < topk) {
    const float scale =
        (renormalize && selected_sum > 0.0f) ? (1.0f / selected_sum) : 1.0f;
    const bool padding = is_padding && is_padding[token] != 0;
    const std::int64_t out_off = static_cast<std::int64_t>(token) * topk + lane;
    topk_weights[out_off] = my_w * scale;
    topk_indices[out_off] =
        padding ? static_cast<Index>(-1) : static_cast<Index>(my_idx);
    token_expert_indices[out_off] = lane * num_tokens + token;
  }
}

}  // namespace infini::ops::mars_topk_softmax_detail

namespace infini::ops {

template <>
class Operator<TopkSoftmax, Device::Type::kMars, 0>
    : public CudaTopkSoftmax<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaTopkSoftmax<Runtime<Device::Type::kMars>>::CudaTopkSoftmax;

  void operator()(const Tensor gating_output, std::optional<Tensor> bias,
                  std::optional<Tensor> is_padding, const bool renormalize,
                  Tensor topk_weights, Tensor topk_indices,
                  Tensor token_expert_indices) const override {
    ValidateCallMetadata(gating_output, bias, is_padding, renormalize,
                         topk_weights, topk_indices, token_expert_indices);
    if (num_tokens_ == 0) return;

    if (num_experts_ <= 256 && topk_ >= 1 && topk_ <= 64 && softcap_ == 0.0f &&
        min_sum_ == 0.0f) {
      auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
          stream_ ? stream_ : nullptr);
      const unsigned grid = static_cast<unsigned>(num_tokens_);
      const auto n_tok = static_cast<std::int32_t>(num_tokens_);
      const auto n_exp = static_cast<std::int32_t>(num_experts_);
      const auto tk = static_cast<std::int32_t>(topk_);
      const auto* pad_ptr =
          is_padding ? reinterpret_cast<const std::uint8_t*>(is_padding->data())
                     : nullptr;
      auto* tw_ptr = reinterpret_cast<float*>(topk_weights.data());
      auto* te_ptr =
          reinterpret_cast<std::int32_t*>(token_expert_indices.data());

      using IndexTypes =
          List<DataType::kInt32, DataType::kUInt32, DataType::kInt64>;
      const int chunks = static_cast<int>((num_experts_ + 63) / 64);

      if (input_dtype_ == DataType::kBFloat16 && !bias.has_value() &&
          renormalize_) {
        const auto* gate_u16 =
            reinterpret_cast<const std::uint16_t*>(gating_output.data());
        DispatchFunc<IndexTypes>(
            {static_cast<int64_t>(index_dtype_)},
            [&](auto list_tag) {
              using Index =
                  TypeMapType<Device::Type::kMars, ListGet<0>(list_tag)>;
              auto* ti_ptr = reinterpret_cast<Index*>(topk_indices.data());
              if (chunks == 2 && tk == 8 && pad_ptr == nullptr) {
                mars_topk_softmax_detail::PackedU32TopkSoftmax128K8NoPadKernel<
                    Index><<<grid, 64, 0, stream>>>(gate_u16, tw_ptr, ti_ptr,
                                                    te_ptr, n_tok, n_exp);
                return;
              }
              auto launch = [&](auto c_tag) {
                constexpr int kC = decltype(c_tag)::value;
                if (tk == 8) {
                  mars_topk_softmax_detail::PackedU32TopkSoftmaxBf16Kernel<
                      kC, 8, Index><<<grid, 64, 0, stream>>>(
                      gate_u16, pad_ptr, tw_ptr, ti_ptr, te_ptr, n_tok, n_exp,
                      tk);
                } else {
                  mars_topk_softmax_detail::PackedU32TopkSoftmaxBf16Kernel<
                      kC, 0, Index><<<grid, 64, 0, stream>>>(
                      gate_u16, pad_ptr, tw_ptr, ti_ptr, te_ptr, n_tok, n_exp,
                      tk);
                }
              };
              if (chunks == 1) {
                launch(std::integral_constant<int, 1>{});
              } else if (chunks == 2) {
                launch(std::integral_constant<int, 2>{});
              } else if (chunks == 3) {
                launch(std::integral_constant<int, 3>{});
              } else {
                launch(std::integral_constant<int, 4>{});
              }
            },
            "MarsPackedU32TopkSoftmax");
        return;
      }

      using InputTypes =
          ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
      const float* bias_ptr =
          bias ? reinterpret_cast<const float*>(bias->data()) : nullptr;
      DispatchFunc<InputTypes, IndexTypes>(
          {static_cast<int64_t>(input_dtype_),
           static_cast<int64_t>(index_dtype_)},
          [&](auto list_tag) {
            using Input =
                TypeMapType<Device::Type::kMars, ListGet<0>(list_tag)>;
            using Index =
                TypeMapType<Device::Type::kMars, ListGet<1>(list_tag)>;
            const auto* gate_ptr =
                reinterpret_cast<const Input*>(gating_output.data());
            auto* ti_ptr = reinterpret_cast<Index*>(topk_indices.data());
            if (chunks == 1) {
              mars_topk_softmax_detail::Wave64TopkSoftmaxGeneralKernel<1, Input,
                                                                       Index>
                  <<<grid, 64, 0, stream>>>(gate_ptr, bias_ptr, pad_ptr, tw_ptr,
                                            ti_ptr, te_ptr, n_tok, n_exp, tk,
                                            renormalize_);
            } else if (chunks == 2) {
              mars_topk_softmax_detail::Wave64TopkSoftmaxGeneralKernel<2, Input,
                                                                       Index>
                  <<<grid, 64, 0, stream>>>(gate_ptr, bias_ptr, pad_ptr, tw_ptr,
                                            ti_ptr, te_ptr, n_tok, n_exp, tk,
                                            renormalize_);
            } else if (chunks == 3) {
              mars_topk_softmax_detail::Wave64TopkSoftmaxGeneralKernel<3, Input,
                                                                       Index>
                  <<<grid, 64, 0, stream>>>(gate_ptr, bias_ptr, pad_ptr, tw_ptr,
                                            ti_ptr, te_ptr, n_tok, n_exp, tk,
                                            renormalize_);
            } else {
              mars_topk_softmax_detail::Wave64TopkSoftmaxGeneralKernel<4, Input,
                                                                       Index>
                  <<<grid, 64, 0, stream>>>(gate_ptr, bias_ptr, pad_ptr, tw_ptr,
                                            ti_ptr, te_ptr, n_tok, n_exp, tk,
                                            renormalize_);
            }
          },
          "MarsWave64TopkSoftmaxGeneral");
      return;
    }

    CudaTopkSoftmax<Runtime<Device::Type::kMars>>::operator()(
        gating_output, bias, is_padding, renormalize, topk_weights,
        topk_indices, token_expert_indices);
  }
};

}  // namespace infini::ops

#endif
