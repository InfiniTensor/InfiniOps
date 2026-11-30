#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace infini::ops {
namespace v4_route_compat {

__device__ __forceinline__ uint32_t WaveMaximum(uint32_t value) {
#if defined(__gfx936__)
  uint32_t other=__builtin_amdgcn_mov_dpp(value,0xb1,0xf,0xf,false);
  value=value>other?value:other;
  other=__builtin_amdgcn_mov_dpp(value,0x4e,0xf,0xf,false);
  value=value>other?value:other;
  other=__builtin_amdgcn_mov_dpp(value,0x141,0xf,0xf,false);
  value=value>other?value:other;
  other=__builtin_amdgcn_mov_dpp(value,0x140,0xf,0xf,false);
  value=value>other?value:other;
  // Complete the row reduction with DPP broadcasts. Only lane 63 is
  // guaranteed to hold the full-wave maximum; read it before returning.
  other=__builtin_amdgcn_mov_dpp(value,0x142,0xa,0xf,false);
  value=value>other?value:other;
  other=__builtin_amdgcn_mov_dpp(value,0x143,0xc,0xf,false);
  value=value>other?value:other;
  return static_cast<uint32_t>(__builtin_amdgcn_readlane(value,63));
#else
#pragma unroll
  for(int offset=32;offset;offset/=2) {
    uint32_t other=__shfl_xor_sync(0xffffffffffffffffull,value,offset,64);
    value=value>other?value:other;
  }
#endif
  return value;
}



__device__ __forceinline__ float RegisterRound(float value) {
#if defined(__gfx936__)
  asm volatile("" : "+v"(value));
  return value;
#else
  volatile float rounded = value;
  return rounded;
#endif
}




// Reproduce the Triton gate's stable log1p expansion and HCU math.
static __device__ float probability(float x) {
  const float exponent =
      __builtin_amdgcn_exp2f(-fabsf(x) * 1.4426950408889634f);
  float shifted = RegisterRound(1.0f + exponent);
  const float log2 = __builtin_amdgcn_logf(shifted);
  const float ln2_hi = __uint_as_float(0x3f317217);
  const float ln2_lo = __uint_as_float(0x3377d1cf);
  const float product = __fmul_rn(log2, ln2_hi);
  float correction = fmaf(log2, ln2_hi, -product);
  correction = fmaf(log2, ln2_lo, correction);
  float natural_log = RegisterRound(fmaf(log2, ln2_hi, correction));
  float numerator = RegisterRound(exponent * natural_log);
  const float log1p = shifted == 1.0f ? exponent : numerator / (shifted - 1.0f);
  return __builtin_amdgcn_sqrtf(fmaxf(x, 0.0f) + log1p);
}

// HCU's hash gate uses stable sqrt(softplus), then a six-lane warp sum.
static __device__ float hash_probability(float x) {
  return sqrtf(fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))));
}

template <class Token>
__device__ void RouteRow(const float* logits, const float* bias,
                         const Token* tokens, const int64_t* hash, float scale,
                         float* weights, int64_t* ids, size_t rows,
                         size_t experts, size_t k, size_t vocab, size_t row) {
  const auto* x = logits + row * experts;
  auto* selected = ids + row * k;
  auto* w = weights + row * k;
  const auto token = tokens ? static_cast<int64_t>(tokens[row]) : -1;
  float norm = 0;
  for (size_t i = 0; i < k; ++i) {
    int64_t id = -1;
    if (hash) {
      if (token >= 0 && size_t(token) < vocab) id = hash[size_t(token) * k + i];
    } else {
      float best = -INFINITY;
      for (size_t j = 0; j < experts; ++j) {
        const float rank = probability(x[j]) + (bias ? bias[j] : 0);
        if (rank <= best) continue;
        bool used = false;
        for (size_t prev = 0; prev < i; ++prev)
          used |= selected[prev] == int64_t(j);
        if (!used) {
          best = rank;
          id = j;
        }
      }
    }
    const bool valid = id >= 0 && size_t(id) < experts;
    selected[i] = valid ? id : -1;
    w[i] = valid ? (hash ? hash_probability(x[id]) : probability(x[id])) : 0.f;
    norm += w[i];
  }
  if (k == 6) {
    // The two reference kernels pack the six weights into lanes differently.
    if (hash) {
      norm = ((w[0] + w[4]) + w[2]) + ((w[1] + w[5]) + w[3]);
    } else {
      float first = RegisterRound((((w[0] + w[1]) + w[2]) + w[3]));
      float second = RegisterRound(w[4] + w[5]);
      norm = first + second;
    }
  }
  for (size_t i = 0; i < k; ++i) w[i] = norm > 0 ? (w[i] / norm) * scale : 0.f;
}
template <class Token>
__global__ void route(const float* logits, const float* bias,
                      const Token* tokens, const int64_t* hash, float scale,
                      float* weights, int64_t* ids, size_t rows, size_t experts,
                      size_t k, size_t vocab) {
  for (size_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
       row += gridDim.x * blockDim.x) {
    RouteRow(logits, bias, tokens, hash, scale, weights, ids, rows, experts, k,
             vocab, row);
  }
}

__device__ __forceinline__ uint64_t RouteKey(float score, unsigned expert) {
  // Comparisons treat both signed zeros as equal; preserve expert-id tie order.
  const uint32_t bits = score == 0.0f ? 0u : __float_as_uint(score);
  const uint32_t ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 32) |
         static_cast<uint32_t>(~expert);
}

__device__ __forceinline__ void SortPair(uint64_t& a, uint64_t& b) {
  const uint64_t hi = a > b ? a : b;
  b = a > b ? b : a;
  a = hi;
}

static __global__ void RouteWave64(const float* logits, const float* bias,
                                   float scale, float* weights, int64_t* ids,
                                   size_t rows) {
  constexpr int kWave = 64;
  constexpr unsigned long long kMask = 0xffffffffffffffffull;
  const int lane = threadIdx.x % kWave;
  const size_t waves = blockDim.x / kWave;
  for (size_t row = blockIdx.x * waves + threadIdx.x / kWave; row < rows;
       row += gridDim.x * waves) {
    uint64_t keys[4];
    float probabilities[4];
    bool unusual = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned expert = lane + i * kWave;
      probabilities[i] = probability(logits[row * 256 + expert]);
      const float score = probabilities[i] + (bias ? bias[expert] : 0.0f);
      unusual |= !isfinite(score);
      keys[i] = RouteKey(score, expert);
    }
    if (__any_sync(kMask, unusual)) {
      if (lane == 0) {
        RouteRow<int64_t>(logits, bias, nullptr, nullptr, scale, weights, ids,
                          rows, 256, 6, 0, row);
      }
      continue;
    }
    SortPair(keys[0], keys[1]);
    SortPair(keys[2], keys[3]);
    SortPair(keys[0], keys[2]);
    SortPair(keys[1], keys[3]);
    SortPair(keys[1], keys[2]);
    int selected = -1;
    float value = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      // Reduce the complete ordered float score first. A wave vote resolves
      // equal scores by the original expert order without a 64-bit reduction.
      const uint32_t local_score = static_cast<uint32_t>(keys[0] >> 32);
      const uint32_t best_score = WaveMaximum(local_score);
      auto winners = __ballot_sync(kMask, local_score == best_score);
      if (winners & (winners - 1)) {
        const unsigned local_expert = ~static_cast<uint32_t>(keys[0]);
#pragma unroll
        for (unsigned group = 0; group < 4; ++group) {
          const auto group_winners = __ballot_sync(
              kMask, local_score == best_score && local_expert / kWave == group);
          if (group_winners) {
            winners = group_winners;
            break;
          }
        }
      }
      const int owner = __ffsll(winners) - 1;
      // The score is already identical on every lane. Broadcast only the
      // expert id; ownership is unique after the deterministic tie vote.
#if defined(__gfx936__)
      const unsigned scalar_owner = __builtin_amdgcn_readfirstlane(owner);
      const unsigned expert = __builtin_amdgcn_readlane(
          ~static_cast<uint32_t>(keys[0]), scalar_owner);
#else
      const unsigned expert = __shfl_sync(
          kMask, ~static_cast<uint32_t>(keys[0]), owner, kWave);
#endif
      if (lane == k) selected = static_cast<int>(expert);
      if (lane == owner) {
        keys[0] = keys[1];
        keys[1] = keys[2];
        keys[2] = keys[3];
        keys[3] = 0;
      }
    }
    // Resolve the six selected probabilities together after selection.
    // Each lane may name a different owner, so shuffle each slot first;
    // selecting the local slot before the shuffle would be incorrect.
    const int owner = lane < 6 ? selected % kWave : 0;
    const int slot = lane < 6 ? selected / kWave : 0;
    const float p0 = __shfl_sync(kMask, probabilities[0], owner, kWave);
    const float p1 = __shfl_sync(kMask, probabilities[1], owner, kWave);
    const float p2 = __shfl_sync(kMask, probabilities[2], owner, kWave);
    const float p3 = __shfl_sync(kMask, probabilities[3], owner, kWave);
    value = slot == 0 ? p0 : slot == 1 ? p1 : slot == 2 ? p2 : p3;
    const float w0 = __shfl_sync(kMask, value, 0, kWave);
    const float w1 = __shfl_sync(kMask, value, 1, kWave);
    const float w2 = __shfl_sync(kMask, value, 2, kWave);
    const float w3 = __shfl_sync(kMask, value, 3, kWave);
    const float w4 = __shfl_sync(kMask, value, 4, kWave);
    const float w5 = __shfl_sync(kMask, value, 5, kWave);
    float first = RegisterRound((((w0 + w1) + w2) + w3));
    float second = RegisterRound(w4 + w5);
    const float norm = first + second;
    if (lane < 6) {
      weights[row * 6 + lane] = norm > 0 ? (value / norm) * scale : 0.0f;
      ids[row * 6 + lane] = selected;
    }
  }
}

static __global__ void RouteExpertParallel(const float* logits, const float* bias,
                                   float scale, float* weights, int64_t* ids,
                                   size_t rows) {
  constexpr int kWave = 64;
  constexpr unsigned long long kMask = 0xffffffffffffffffull;
  const int lane = threadIdx.x % kWave;
  // One CTA computes all expert probabilities concurrently. The first
  // wave selects from the shared probabilities after the publication barrier.
  // There is one row per CTA, so exiting the other waves cannot race a reuse.
  __shared__ float shared_probability[256];
  const size_t row = blockIdx.x;
  shared_probability[threadIdx.x] = probability(logits[row * 256 + threadIdx.x]);
  __syncthreads();
  if (threadIdx.x >= kWave) return;
  {
    uint64_t keys[4];
    float probabilities[4];
    bool unusual = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned expert = lane + i * kWave;
      probabilities[i] = shared_probability[expert];
      const float score = probabilities[i] + (bias ? bias[expert] : 0.0f);
      unusual |= !isfinite(score);
      keys[i] = RouteKey(score, expert);
    }
    if (__any_sync(kMask, unusual)) {
      if (lane == 0) {
        RouteRow<int64_t>(logits, bias, nullptr, nullptr, scale, weights, ids,
                          rows, 256, 6, 0, row);
      }
      return;
    }
    SortPair(keys[0], keys[1]);
    SortPair(keys[2], keys[3]);
    SortPair(keys[0], keys[2]);
    SortPair(keys[1], keys[3]);
    SortPair(keys[1], keys[2]);
    int selected = -1;
    float value = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      // Reduce the complete ordered float score first. A wave vote resolves
      // equal scores by the original expert order without a 64-bit reduction.
      const uint32_t local_score = static_cast<uint32_t>(keys[0] >> 32);
      const uint32_t best_score = WaveMaximum(local_score);
      auto winners = __ballot_sync(kMask, local_score == best_score);
      if (winners & (winners - 1)) {
        const unsigned local_expert = ~static_cast<uint32_t>(keys[0]);
#pragma unroll
        for (unsigned group = 0; group < 4; ++group) {
          const auto group_winners = __ballot_sync(
              kMask, local_score == best_score && local_expert / kWave == group);
          if (group_winners) {
            winners = group_winners;
            break;
          }
        }
      }
      const int owner = __ffsll(winners) - 1;
      // The score is already identical on every lane. Broadcast only the
      // expert id; ownership is unique after the deterministic tie vote.
#if defined(__gfx936__)
      const unsigned scalar_owner = __builtin_amdgcn_readfirstlane(owner);
      const unsigned expert = __builtin_amdgcn_readlane(
          ~static_cast<uint32_t>(keys[0]), scalar_owner);
#else
      const unsigned expert = __shfl_sync(
          kMask, ~static_cast<uint32_t>(keys[0]), owner, kWave);
#endif
      if (lane == k) selected = static_cast<int>(expert);
      if (lane == owner) {
        keys[0] = keys[1];
        keys[1] = keys[2];
        keys[2] = keys[3];
        keys[3] = 0;
      }
    }
    // Resolve the six selected probabilities together after selection.
    // Each lane may name a different owner, so shuffle each slot first;
    // selecting the local slot before the shuffle would be incorrect.
    const int owner = lane < 6 ? selected % kWave : 0;
    const int slot = lane < 6 ? selected / kWave : 0;
    const float p0 = __shfl_sync(kMask, probabilities[0], owner, kWave);
    const float p1 = __shfl_sync(kMask, probabilities[1], owner, kWave);
    const float p2 = __shfl_sync(kMask, probabilities[2], owner, kWave);
    const float p3 = __shfl_sync(kMask, probabilities[3], owner, kWave);
    value = slot == 0 ? p0 : slot == 1 ? p1 : slot == 2 ? p2 : p3;
    #if defined(__gfx936__)
    const float w0 = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(value), 0));
#else
    const float w0 = __shfl_sync(kMask, value, 0, kWave);
#endif
    #if defined(__gfx936__)
    const float w1 = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(value), 1));
#else
    const float w1 = __shfl_sync(kMask, value, 1, kWave);
#endif
    #if defined(__gfx936__)
    const float w2 = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(value), 2));
#else
    const float w2 = __shfl_sync(kMask, value, 2, kWave);
#endif
    #if defined(__gfx936__)
    const float w3 = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(value), 3));
#else
    const float w3 = __shfl_sync(kMask, value, 3, kWave);
#endif
    #if defined(__gfx936__)
    const float w4 = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(value), 4));
#else
    const float w4 = __shfl_sync(kMask, value, 4, kWave);
#endif
    #if defined(__gfx936__)
    const float w5 = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(value), 5));
#else
    const float w5 = __shfl_sync(kMask, value, 5, kWave);
#endif
    float first = RegisterRound((((w0 + w1) + w2) + w3));
    float second = RegisterRound(w4 + w5);
    const float norm = first + second;
    if (lane < 6) {
      weights[row * 6 + lane] = norm > 0 ? (value / norm) * scale : 0.0f;
      ids[row * 6 + lane] = selected;
    }
  }
}


}  // namespace v4_route_compat

}  // namespace infini::ops
