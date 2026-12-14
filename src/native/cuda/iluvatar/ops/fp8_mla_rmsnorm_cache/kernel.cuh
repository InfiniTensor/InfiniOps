#ifndef INFINI_OPS_ILUVATAR_FP8_MLA_RMSNORM_CACHE_KERNEL_CUH_
#define INFINI_OPS_ILUVATAR_FP8_MLA_RMSNORM_CACHE_KERNEL_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>

#include "native/cuda/iluvatar/ops/common/fp8_utils.cuh"

namespace infini::ops {
namespace fp8_mla_rmsnorm_cache_detail {
using fp8_utils::fp8_e4m3_decode;
using fp8_utils::fp8_e4m3_encode;

constexpr size_t LATENT_DIM = 512;
constexpr size_t GROUP_SIZE = 128;
constexpr size_t NUM_GROUPS = LATENT_DIM / GROUP_SIZE;
constexpr size_t ROPE_DIM = 64;
constexpr size_t VENDOR_CACHE_STRIDE = LATENT_DIM + ROPE_DIM;
constexpr size_t CACHE_STRIDE =
    LATENT_DIM + NUM_GROUPS * sizeof(float) + ROPE_DIM * sizeof(__nv_bfloat16);

__global__ void fp8MlaRmsnormCacheKernel(
    uint8_t* __restrict__ cache, __nv_bfloat16* __restrict__ vendor_cache,
    const __nv_bfloat16* __restrict__ compressed_kv,
    const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ rope,
    const int64_t* __restrict__ slot_mapping, size_t compressed_kv_stride,
    size_t rope_stride, size_t num_cache_tokens, size_t num_tokens, float eps) {
  const size_t column = threadIdx.x;
  for (size_t token = blockIdx.x; token < num_tokens; token += gridDim.x) {
    const int64_t slot_raw = slot_mapping[token];
    if (slot_raw < 0 || static_cast<size_t>(slot_raw) >= num_cache_tokens) {
      continue;
    }

    extern __shared__ float scratch[];
    const float input =
        __bfloat162float(compressed_kv[token * compressed_kv_stride + column]);
    scratch[column] = input * input;
    __syncthreads();
    for (size_t stride = LATENT_DIM / 2; stride > 0; stride >>= 1) {
      if (column < stride) {
        scratch[column] += scratch[column + stride];
      }
      __syncthreads();
    }
    const float inv_rms =
        rsqrtf(scratch[0] / static_cast<float>(LATENT_DIM) + eps);
    const __nv_bfloat16 normalized = __float2bfloat16_rn(
        input * inv_rms * __bfloat162float(norm_weight[column]));
    const float value = __bfloat162float(normalized);
    scratch[column] = fabsf(value);
    __syncthreads();

    const size_t group = column / GROUP_SIZE;
    const size_t lane = column % GROUP_SIZE;
    const size_t group_base = group * GROUP_SIZE;
    for (size_t stride = GROUP_SIZE / 2; stride > 0; stride >>= 1) {
      if (lane < stride) {
        scratch[group_base + lane] = fmaxf(scratch[group_base + lane],
                                           scratch[group_base + lane + stride]);
      }
      __syncthreads();
    }
    const float abs_max = scratch[group_base];
    const float scale = abs_max > 0.0f ? abs_max / 448.0f : 0.0f;

    const size_t slot = static_cast<size_t>(slot_raw);
    uint8_t* cache_entry = cache + slot * CACHE_STRIDE;
    const float quantized =
        scale > 0.0f ? fminf(448.0f, fmaxf(-448.0f, value / scale)) : 0.0f;
    const uint8_t fp8_value = fp8_e4m3_encode(quantized);
    cache_entry[column] = fp8_value;
    if (lane == 0) {
      reinterpret_cast<float*>(cache_entry + LATENT_DIM)[group] = scale;
    }
    const __nv_bfloat16 rope_value = column < ROPE_DIM
                                         ? rope[token * rope_stride + column]
                                         : __float2bfloat16_rn(0.0f);
    if (column < ROPE_DIM) {
      reinterpret_cast<__nv_bfloat16*>(cache_entry + LATENT_DIM +
                                       NUM_GROUPS * sizeof(float))[column] =
          rope_value;
    }
    if (vendor_cache != nullptr) {
      auto* vendor_entry = vendor_cache + slot * VENDOR_CACHE_STRIDE;
      vendor_entry[column] =
          __float2bfloat16_rn(fp8_e4m3_decode(fp8_value) * scale);
      if (column < ROPE_DIM) {
        vendor_entry[LATENT_DIM + column] = rope_value;
      }
    }
  }
}

}  // namespace fp8_mla_rmsnorm_cache_detail
}  // namespace infini::ops

#endif
