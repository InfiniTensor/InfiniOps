#ifndef INFINI_OPS_ILUVATAR_FP8_INDEXER_QUANT_KERNEL_CUH_
#define INFINI_OPS_ILUVATAR_FP8_INDEXER_QUANT_KERNEL_CUH_

#include <cuda_runtime_api.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

#include "native/cuda/iluvatar/ops/common/fp8_utils.cuh"

namespace infini::ops {
namespace fp8_indexer_quant_detail {
using fp8_utils::fp8_e4m3_decode;
using fp8_utils::fp8_e4m3_encode;

template <typename T>
__device__ __forceinline__ float to_float(T value);

template <>
__device__ __forceinline__ float to_float<half>(half value) {
    return __half2float(value);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T from_float(float value);

template <>
__device__ __forceinline__ half from_float<half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

__device__ __forceinline__ float vendor_fp8_quotient(float value, float scale) {
    const float reciprocal = __frcp_rn(scale);
    const float quotient = value * reciprocal;
    const float residual = fmaf(-scale, quotient, value);
    return fmaf(residual, reciprocal, quotient);
}

template <typename T>
__global__ void fp8IndexerQuantKernel(
    uint8_t *__restrict__ q_fp8,
    float *__restrict__ weights_fp32,
    const T *__restrict__ q,
    const T *__restrict__ weights,
    size_t head_dim) {
    const size_t group = blockIdx.x;
    const size_t column = threadIdx.x;
    const float value = column < head_dim
                          ? to_float(q[group * head_dim + column])
                          : 0.0f;

    extern __shared__ float reduction[];
    reduction[column] = fabsf(value);
    __syncthreads();
    for (size_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (column < stride) {
            reduction[column] = fmaxf(reduction[column], reduction[column + stride]);
        }
        __syncthreads();
    }

    if (column == 0) {
        const float abs_max = fmaxf(reduction[0], 1.0e-4f);
        const float scale_raw = abs_max / 448.0f;
        reduction[0] = exp2f(ceilf(log2f(scale_raw)));
        weights_fp32[group] = to_float(weights[group]) * reduction[0];
    }
    __syncthreads();

    if (column < head_dim) {
        const float quantized = fminf(448.0f, fmaxf(-448.0f, value / reduction[0]));
        q_fp8[group * head_dim + column] = fp8_e4m3_encode(quantized);
    }
}

template <typename T>
__global__ void fusedFp8IndexerKernel(
    uint8_t *__restrict__ q_fp8,
    float *__restrict__ weights_fp32,
    uint8_t *__restrict__ k_cache,
    const T *__restrict__ q_raw,
    const T *__restrict__ k_weights,
    const T *__restrict__ norm_weight,
    const T *__restrict__ norm_bias,
    const int64_t *__restrict__ positions,
    const T *__restrict__ cos_sin_cache,
    const int64_t *__restrict__ slot_mapping,
    size_t num_heads,
    size_t head_dim,
    size_t rope_dim,
    size_t num_cache_blocks,
    size_t block_size,
    size_t cache_stride,
    size_t max_positions,
    float eps,
    float weights_scale) {
    const size_t work_per_token = num_heads + 1;
    const size_t token = blockIdx.x / work_per_token;
    const size_t work = blockIdx.x % work_per_token;
    const size_t column = threadIdx.x;
    const int64_t position_raw = positions[token];
    const size_t position = position_raw >= 0
                                 && static_cast<size_t>(position_raw) < max_positions
                              ? static_cast<size_t>(position_raw)
                              : 0;
    const size_t half_rope_dim = rope_dim / 2;

    extern __shared__ float shared[];
    float *values = shared;
    float *scratch = shared + head_dim;

    if (work < num_heads) {
        const size_t group = token * num_heads + work;
        const size_t q_base = group * head_dim;
        float value = to_float(q_raw[q_base + column]);
        if (column < rope_dim) {
            const size_t pair = column & ~size_t(1);
            const float x0 = to_float(q_raw[q_base + pair]);
            const float x1 = to_float(q_raw[q_base + pair + 1]);
            const size_t angle = column / 2;
            const size_t cache_base = position * rope_dim;
            const float cosine = to_float(cos_sin_cache[cache_base + angle]);
            const float sine = to_float(
                cos_sin_cache[cache_base + half_rope_dim + angle]);
            value = (column & 1) != 0
                      ? x0 * sine + x1 * cosine
                      : x0 * cosine - x1 * sine;
        }
        value = to_float(from_float<T>(value));
        scratch[column] = fabsf(value);
        __syncthreads();
        for (size_t stride = head_dim / 2; stride > 0; stride >>= 1) {
            if (column < stride) {
                scratch[column] = fmaxf(scratch[column], scratch[column + stride]);
            }
            __syncthreads();
        }
        if (column == 0) {
            const float abs_max = fmaxf(scratch[0], 1.0e-4f);
            const float scale_raw = abs_max / 448.0f;
            scratch[0] = exp2f(ceilf(log2f(scale_raw)));
            const T scaled_weight = from_float<T>(
                to_float(k_weights[token * (head_dim + num_heads)
                                   + head_dim + work])
                * weights_scale);
            weights_fp32[group] = to_float(scaled_weight) * scratch[0];
        }
        __syncthreads();
        const float quantized = fminf(
            448.0f, fmaxf(-448.0f, value / scratch[0]));
        q_fp8[q_base + column] = fp8_e4m3_encode(quantized);
        return;
    }

    const int64_t slot_raw = slot_mapping[token];
    if (slot_raw < 0
        || static_cast<size_t>(slot_raw) >= num_cache_blocks * block_size) {
        return;
    }
    const size_t kw_base = token * (head_dim + num_heads);
    const size_t half_head_dim = head_dim / 2;
    const bool active_lane = column < half_head_dim;
    const size_t column0 = column * 2;
    const size_t column1 = column0 + 1;
    float input0 = 0.0f;
    float input1 = 0.0f;
    if (active_lane) {
        input0 = to_float(k_weights[kw_base + column0]);
        input1 = to_float(k_weights[kw_base + column1]);
        // Match the vendor fused kernel: one 64-lane wave owns an adjacent
        // BF16 pair and accumulates x0^2 with a fused multiply-add.
        values[column] = input0 + input1;
        scratch[column] = fmaf(input0, input0, input1 * input1);
    }
    __syncthreads();
    for (size_t stride = half_head_dim / 2; stride > 0; stride >>= 1) {
        if (column < stride) {
            values[column] += values[column + stride];
            scratch[column] += scratch[column + stride];
        }
        __syncthreads();
    }
    const float inv_head_dim = 1.0f / static_cast<float>(head_dim);
    const float mean = values[0] * inv_head_dim;
    const float variance = fmaf(scratch[0], inv_head_dim, -mean * mean);
    const float inv_std = rsqrtf(variance + eps);
    if (active_lane) {
        const float normalized0 = fmaf(
            (input0 - mean) * inv_std,
            to_float(norm_weight[column0]),
            to_float(norm_bias[column0]));
        const float normalized1 = fmaf(
            (input1 - mean) * inv_std,
            to_float(norm_weight[column1]),
            to_float(norm_bias[column1]));
        values[column0] = normalized0;
        values[column1] = normalized1;
    }
    __syncthreads();

    float value0 = 0.0f;
    float value1 = 0.0f;
    if (active_lane) {
        value0 = values[column0];
        value1 = values[column1];
    }
    if (active_lane && column0 < rope_dim) {
        const float x0 = value0;
        const float x1 = value1;
        const size_t angle = column;
        const size_t cache_base = position * rope_dim;
        const float cosine = to_float(cos_sin_cache[cache_base + angle]);
        const float sine = to_float(
            cos_sin_cache[cache_base + half_rope_dim + angle]);
        const float x1_sine = x1 * sine;
        const float x0_sine = x0 * sine;
        value0 = fmaf(x0, cosine, -x1_sine);
        value1 = fmaf(x1, cosine, x0_sine);
    }
    if (active_lane) {
        value0 = to_float(from_float<T>(value0));
        value1 = to_float(from_float<T>(value1));
    }
    if (active_lane) {
        scratch[column] = fmaxf(fabsf(value0), fabsf(value1));
    }
    __syncthreads();
    for (size_t stride = half_head_dim / 2; stride > 0; stride >>= 1) {
        if (column < stride) {
            scratch[column] = fmaxf(scratch[column], scratch[column + stride]);
        }
        __syncthreads();
    }
    if (column == 0) {
        const float abs_max = fmaxf(scratch[0], 1.0e-4f);
        const float scale_raw = abs_max / 448.0f;
        scratch[0] = exp2f(ceilf(log2f(scale_raw)));
    }
    __syncthreads();

    const size_t slot = static_cast<size_t>(slot_raw);
    const size_t cache_block = slot / block_size;
    const size_t cache_offset = slot % block_size;
    uint8_t *cache_base = k_cache
                        + cache_block * block_size * cache_stride;
    if (active_lane) {
        uint8_t *cache_values = cache_base + cache_offset * head_dim;
        const float quantized0 = fminf(
            448.0f, fmaxf(-448.0f, vendor_fp8_quotient(value0, scratch[0])));
        const float quantized1 = fminf(
            448.0f, fmaxf(-448.0f, vendor_fp8_quotient(value1, scratch[0])));
        cache_values[column0] = fp8_e4m3_encode(quantized0);
        cache_values[column1] = fp8_e4m3_encode(quantized1);
    }
    if (column == 0) {
        *reinterpret_cast<float *>(
            cache_base + block_size * head_dim
            + cache_offset * sizeof(float))
            = scratch[0];
    }
}

}  // namespace fp8_indexer_quant_detail
}  // namespace infini::ops

#endif
