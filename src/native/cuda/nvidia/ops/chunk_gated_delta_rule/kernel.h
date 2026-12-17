#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>

#include "base/chunk_gated_delta_rule.h"
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/chunk_gated_delta_rule/kernel.h"

namespace infini::ops {

namespace chunk_gated_delta_rule_detail {

__device__ inline float warp_sum(float x) {
#pragma unroll
  for (int d = 8; d; d >>= 1)
    x += __shfl_xor_sync(0xffffu << (threadIdx.x & 16), x, d, 16);
  return x;
}

// A half warp owns one value channel and its 128-element recurrent state.
// Keep the state in FP32 registers for the entire packed sequence.
static __global__ void packed_bf16_128(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const float* g, const float* beta, __nv_bfloat16* state, const void* cu,
    const void* initial, const void* final, __nv_bfloat16* out, Layout p) {
  const int row = blockIdx.x, h = blockIdx.y, kh = h / p.ratio;
  const int lane = threadIdx.x % 16;
  const int dv = (blockIdx.z * blockDim.x + threadIdx.x) / 16;
  const auto begin = loadOptionalIndex(cu, p.cu_i64, row, 0);
  const auto end = loadOptionalIndex(cu, p.cu_i64, row + 1, 0);
  const auto src = loadOptionalIndex(initial, p.initial_i64, row, row);
  const auto dst = loadOptionalIndex(final, p.final_i64, row, row);
  if (begin < 0 || end < begin || end > p.T || src < 0 || src >= p.pool ||
      dst < 0 || dst >= p.pool)
    return;
  const auto base = h * p.s[5][1] + dv * p.s[5][2];
  float mem[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    mem[j] = __bfloat162float(
        state[src * p.s[5][0] + base + (lane * 8 + j) * p.s[5][3]]);
  // Each half warp normalizes one time step for all value channels in
  // this block. Read each Q/K vector once per tile.
  constexpr int channels = 8;
  constexpr int tile = 16;
  __shared__ float4 data[tile][4][16];
  __shared__ float values[tile][8];
  __shared__ float scales[tile][2];
  for (auto t0 = begin; t0 < end; t0 += tile) {
    __syncthreads();
    for (int u = threadIdx.x / 16; u < tile; u += channels) {
      auto t = t0 + u;
      if (t < end) {
        const uint4 qr = *reinterpret_cast<const uint4*>(
            q + t * p.s[0][1] + kh * p.s[0][2] + lane * 8);
        const uint4 kr = *reinterpret_cast<const uint4*>(
            k + t * p.s[1][1] + kh * p.s[1][2] + lane * 8);
        float qn = 0, kn = 0;
        float4 qv[2], kv[2];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float x =
              __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&qr)[j]);
          float y =
              __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&kr)[j]);
          reinterpret_cast<float*>(qv)[j] = x;
          reinterpret_cast<float*>(kv)[j] = y;
          qn += x * x;
          kn += y * y;
        }
        const float qs = rsqrtf(warp_sum(qn) + 1e-6f) * rsqrtf(128.f);
        const float ks = rsqrtf(warp_sum(kn) + 1e-6f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          reinterpret_cast<float*>(qv)[j] *= qs;
          reinterpret_cast<float*>(kv)[j] *= ks;
        }
        data[u][0][lane] = qv[0];
        data[u][1][lane] = qv[1];
        data[u][2][lane] = kv[0];
        data[u][3][lane] = kv[1];
        if (!lane) {
          scales[u][0] = expf(g[t * p.s[3][1] + h * p.s[3][2]]);
          scales[u][1] = beta[t * p.s[4][1] + h * p.s[4][2]];
        }
      }
    }

    for (int i = threadIdx.x; i < tile * channels; i += blockDim.x) {
      int u = i / channels, c = i % channels;
      auto t = t0 + u;
      if (t < end)
        values[u][c] = __bfloat162float(
            v[t * p.s[2][1] + h * p.s[2][2] + blockIdx.z * channels + c]);
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < tile; u++) {
      auto t = t0 + u;
      if (t >= end) break;
      float4 qv[2] = {data[u][0][lane], data[u][1][lane]};
      float4 kv[2] = {data[u][2][lane], data[u][3][lane]};
      const float *key = reinterpret_cast<float*>(kv),
                  *query = reinterpret_cast<float*>(qv);
      const float value = values[u][threadIdx.x / 16], decay = scales[u][0],
                  rate = scales[u][1];
      float projection = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        projection += key[j] * mem[j];
      }
      const float delta = rate * (value - decay * warp_sum(projection));
      float result = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        mem[j] = decay * mem[j] + key[j] * delta;
        result += query[j] * mem[j];
      }
      result = warp_sum(result);
      if (lane == 0)
        out[t * p.s[9][1] + h * p.s[9][2] + dv] = __float2bfloat16(result);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j)
    state[dst * p.s[5][0] + base + (lane * 8 + j) * p.s[5][3]] =
        __float2bfloat16(mem[j]);
}

struct NvidiaPacked {
  template <typename Data, typename Gate, size_t D, typename Ptr>
  static bool Launch(dim3 grid, cudaStream_t stream, const Ptr& ptr,
                     const Layout& layout) {
    if constexpr (D == 128 && std::is_same_v<Data, __nv_bfloat16> &&
                  std::is_same_v<Gate, float>) {
      // Each lane reads eight adjacent BF16 elements of Q and K.
      const auto aligned = [&](int idx) {
        return (reinterpret_cast<uintptr_t>(ptr(idx)) % 16 == 0) &&
               layout.s[idx][1] % 8 == 0 && layout.s[idx][2] % 8 == 0;
      };
      if (layout.packed && layout.norm && ptr(7) && ptr(8) && aligned(0) &&
          aligned(1)) {
        grid.z = 16;
        chunk_gated_delta_rule_detail::
            packed_bf16_128<<<grid, 128, 0, stream>>>(
                static_cast<const Data*>(ptr(0)),
                static_cast<const Data*>(ptr(1)),
                static_cast<const Data*>(ptr(2)),
                static_cast<const Gate*>(ptr(3)),
                static_cast<const Gate*>(ptr(4)), static_cast<Data*>(ptr(5)),
                ptr(6), ptr(7), ptr(8), static_cast<Data*>(ptr(9)), layout);
        return true;
      }
    }

    return false;
  }
};
}  // namespace chunk_gated_delta_rule_detail

// NVIDIA provider for the shared CUDA chunked-prefill gated-delta-rule
// kernel. The shared host path performs the shape/extent/workspace
// validation; NVIDIA adds the device guard, the per-device block-size
// precheck, and the post-launch error check.
template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kNvidia>
    : public CudaChunkGatedDeltaRule<
          Runtime<Device::Type::kNvidia>,
          chunk_gated_delta_rule_detail::NvidiaPacked> {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_state, bool use_qk_l2norm,
           size_t chunk_size)
      : CudaChunkGatedDeltaRule<Runtime<Device::Type::kNvidia>,
                                chunk_gated_delta_rule_detail::NvidiaPacked>(
            q, k, v, g, beta, initial_state, cu_seqlens, initial_state_indices,
            final_state_indices, out, final_state, use_qk_l2norm, chunk_size) {
    if (device_.type() != Device::Type::kNvidia)
      throw std::invalid_argument("chunk delta requires NVIDIA");
    CheckDevice();
    cudaDeviceProp property{};
    if (cudaGetDeviceProperties(&property, device_.index()) != cudaSuccess ||
        property.maxThreadsPerBlock < int(D_))
      throw std::runtime_error("chunk delta CUDA block size unsupported");
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state, bool use_qk_l2norm,
                  size_t chunk_size) const override {
    CheckDevice();
    CudaChunkGatedDeltaRule<Runtime<Device::Type::kNvidia>,
                            chunk_gated_delta_rule_detail::NvidiaPacked>::
    operator()(q, k, v, g, beta, initial_state, cu_seqlens,
               initial_state_indices, final_state_indices, out, final_state,
               use_qk_l2norm, chunk_size);
    if (cudaPeekAtLastError() != cudaSuccess)
      throw std::runtime_error("chunk delta CUDA launch failed");
  }

 private:
  void CheckDevice() const {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess)
      throw std::runtime_error("chunk delta device query failed");
    if (device != device_.index())
      throw std::invalid_argument("chunk delta owner device mismatch");
  }
};

}  // namespace infini::ops
