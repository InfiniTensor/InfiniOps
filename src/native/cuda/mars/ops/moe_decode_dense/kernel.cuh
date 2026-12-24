#ifndef INFINI_OPS_CUDA_MOE_DECODE_DENSE_KERNEL_CUH_
#define INFINI_OPS_CUDA_MOE_DECODE_DENSE_KERNEL_CUH_

// Two-kernel MoE expert MLP for decode. One warp owns one output channel and
// reduces the contraction dimension across lanes with 16-byte loads, so the
// expert weights stream at full width while the activation stays in registers.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <hcr/hc_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "native/cuda/caster.cuh"
#include "native/cuda/load_packed.cuh"

namespace infini::ops {
namespace {

constexpr int kWarps = 8;

template <typename T>
__device__ __forceinline__ float to_float(T value);
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}
template <>
__device__ __forceinline__ float to_float<__half>(__half value) {
  return __half2float(value);
}

template <typename T>
__device__ __forceinline__ T from_float(float value);
template <>
__device__ __forceinline__ __nv_bfloat16
from_float<__nv_bfloat16>(float value) {
  return __float2bfloat16(value);
}
template <>
__device__ __forceinline__ __half from_float<__half>(float value) {
  return __float2half(value);
}

// Eight contiguous channels of a 16-byte load, widened to float.
template <typename T>
__device__ __forceinline__ void unpack8(const uint4& packed, float* out) {
  const T* values = reinterpret_cast<const T*>(&packed);
#pragma unroll
  for (int j = 0; j < 8; ++j) out[j] = to_float(values[j]);
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, distance);
  }
  return value;
}

template <typename T, bool aligned, bool fixed>
__global__ void moe_decode_act_kernel(
    T* __restrict__ act, const T* __restrict__ x, const T* __restrict__ w13,
    const int* __restrict__ ids, int64_t experts, int64_t hidden_arg,
    int64_t intermediate_arg, int64_t topk_arg) {
  const int64_t hidden = fixed ? 2048 : hidden_arg;
  const int64_t intermediate = fixed ? 256 : intermediate_arg;
  const int64_t topk = fixed ? 9 : topk_arg;
  extern __shared__ __align__(16) unsigned char x_shared_raw[];
  T* x_shared = reinterpret_cast<T*>(x_shared_raw);
  const int64_t token = blockIdx.x;
  const int64_t route = blockIdx.y;
  const int64_t expert = ids[token * topk + route];
  if (expert < 0 || expert >= experts) return;  // uniform for the block
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int64_t k = threadIdx.x * 8; k < hidden; k += blockDim.x * 8) {
    *reinterpret_cast<uint4*>(x_shared + k) =
        LoadPacked16<aligned>(x + token * hidden + k);
  }
  __syncthreads();
  const int64_t channel = static_cast<int64_t>(blockIdx.z) * kWarps + warp;
  if (channel >= intermediate) return;
  const T* gate_w = w13 + (expert * 2 * intermediate + channel) * hidden;
  const T* up_w = gate_w + intermediate * hidden;
  float gate = 0.0f, up = 0.0f;
  for (int64_t k = lane * 8; k < hidden; k += 256) {
    uint4 packed[3];
    packed[0] = LoadPacked16<aligned>(gate_w + k);
    packed[1] = LoadPacked16<aligned>(up_w + k);
    packed[2] = LoadPacked16<true>(x_shared + k);
    float g[8], u[8], xv[8];
    unpack8<T>(packed[0], g);
    unpack8<T>(packed[1], u);
    unpack8<T>(packed[2], xv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      gate = fmaf(g[j], xv[j], gate);
      up = fmaf(u[j], xv[j], up);
    }
  }
  gate = warp_sum(gate);
  up = warp_sum(up);
  if (lane == 0) {
    // Same rounding as the unfused path: bf16 gate/up, float SwiGLU, bf16 act.
    const float gate_rounded = to_float(from_float<T>(gate));
    const float up_rounded = to_float(from_float<T>(up));
    act[(token * topk + route) * intermediate + channel] = from_float<T>(
        up_rounded * (gate_rounded / (1.0f + expf(-gate_rounded))));
  }
}

template <typename T, int kMaxPrefetch, bool aligned, bool fixed>
__global__ void moe_decode_combine_kernel(
    T* __restrict__ out, const T* __restrict__ act, const T* __restrict__ w2,
    const float* __restrict__ weights, const int* __restrict__ ids,
    int64_t experts, int64_t hidden_arg, int64_t intermediate_arg,
    int64_t topk_arg) {
  const int64_t hidden = fixed ? 2048 : hidden_arg;
  const int64_t intermediate = fixed ? 256 : intermediate_arg;
  const int64_t topk = fixed ? 9 : topk_arg;
  // Two warps share one output channel and each takes about half the routes.
  // All of a warp's route data is prefetched into registers before any dot is
  // computed: the sequential load -> dot -> shuffle chain left roughly one
  // request in flight per warp and the kernel reached only ~0.7 TB/s.
  constexpr int kChannels = kWarps / 2;
  const int64_t token = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int64_t channel =
      static_cast<int64_t>(blockIdx.y) * kChannels + (warp >> 1);
  const int slot = warp >> 1;
  const int half = warp & 1;
  __shared__ float dots[kChannels][32];
  const bool active = channel < hidden;
  const int split = static_cast<int>((topk + 1) / 2);
  const int route_begin = half ? split : 0;
  const int route_end = half ? static_cast<int>(topk) : split;
  const int routes = route_end - route_begin;
  if (active) {
    if (intermediate == 256 && routes <= kMaxPrefetch) {
      uint4 weight_packed[kMaxPrefetch];
      uint4 act_packed[kMaxPrefetch];
#pragma unroll
      for (int r = 0; r < kMaxPrefetch; ++r) {
        if (r < routes) {
          const int64_t expert = ids[token * topk + route_begin + r];
          if (expert >= 0 && expert < experts) {  // uniform for the warp
            weight_packed[r] = LoadPacked16<aligned>(
                w2 + (expert * hidden + channel) * intermediate + lane * 8);
            act_packed[r] = LoadPacked16<aligned>(
                act + (token * topk + route_begin + r) * intermediate +
                lane * 8);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kMaxPrefetch; ++r) {
        if (r < routes) {
          const int64_t expert = ids[token * topk + route_begin + r];
          if (expert < 0 || expert >= experts)
            continue;  // uniform for the warp
          float w[8], a[8];
          unpack8<T>(weight_packed[r], w);
          unpack8<T>(act_packed[r], a);
          float dot = 0.0f;
#pragma unroll
          for (int j = 0; j < 8; ++j) dot = fmaf(w[j], a[j], dot);
          dot = warp_sum(dot);
          if (lane == 0) dots[slot][route_begin + r] = dot;
        }
      }
    } else {
      for (int route = route_begin; route < route_end; ++route) {
        const int64_t expert = ids[token * topk + route];
        if (expert < 0 || expert >= experts) continue;  // uniform for the warp
        const T* weight_row = w2 + (expert * hidden + channel) * intermediate;
        const T* act_row = act + (token * topk + route) * intermediate;
        float dot = 0.0f;
        for (int64_t i = lane * 8; i < intermediate; i += 256) {
          float w[8], a[8];
          unpack8<T>(LoadPacked16<aligned>(weight_row + i), w);
          unpack8<T>(LoadPacked16<aligned>(act_row + i), a);
#pragma unroll
          for (int j = 0; j < 8; ++j) dot = fmaf(w[j], a[j], dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) dots[slot][route] = dot;
      }
    }
  }
  __syncthreads();
  if (active && half == 0 && lane == 0) {
    // Same order and rounding as the unfused path: each expert output is
    // stored in the tensor dtype before the weighted sum.
    float sum = 0.0f;
    for (int route = 0; route < topk; ++route) {
      const int64_t expert = ids[token * topk + route];
      if (expert < 0 || expert >= experts) continue;
      sum = fmaf(weights[token * topk + route],
                 to_float(from_float<T>(dots[slot][route])), sum);
    }
    out[token * hidden + channel] = from_float<T>(sum);
  }
}

}  // namespace

}  // namespace infini::ops
#endif
