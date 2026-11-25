#ifndef INFINI_OPS_ILUVATAR_FP8_SPARSE_MLA_KERNEL_CUH_
#define INFINI_OPS_ILUVATAR_FP8_SPARSE_MLA_KERNEL_CUH_

#include <cuda_runtime_api.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

#include "native/cuda/iluvatar/ops/common/fp8_utils.cuh"

namespace infini::ops {
namespace fp8_sparse_mla_detail {
using fp8_utils::fp8_e4m3_decode;
using fp8_utils::fp8_e4m3_encode;


constexpr size_t THREADS = 256;
constexpr size_t GROUP_SIZE = 64;
constexpr size_t LANES_PER_KEY = 4;
constexpr size_t LATENT_DIM = 512;
constexpr size_t ROPE_DIM = 64;
constexpr size_t HEAD_DIM = LATENT_DIM + ROPE_DIM;
constexpr size_t VALUE_DIM = LATENT_DIM;
constexpr size_t CACHE_STRIDE = LATENT_DIM + 4 * sizeof(float)
                              + ROPE_DIM * sizeof(__nv_bfloat16);
constexpr size_t MAX_GROUPS = 64;

__global__ void fp8SparseMlaGroupKernel(
    float *__restrict__ partial,
    float *__restrict__ group_maxs,
    float *__restrict__ group_sums,
    const __nv_bfloat16 *__restrict__ query,
    const uint8_t *__restrict__ kv_cache,
    const int32_t *__restrict__ indices,
    const int32_t *__restrict__ topk_lens,
    size_t num_heads,
    size_t num_cache_tokens,
    size_t topk,
    size_t groups,
    float softmax_scale) {
    const size_t group = blockIdx.x;
    const size_t head = blockIdx.y;
    const size_t token = blockIdx.z;
    const size_t thread = threadIdx.x;
    const size_t lane = thread % LANES_PER_KEY;
    const size_t key_in_group = thread / LANES_PER_KEY;
    const size_t key_slot = group * GROUP_SIZE + key_in_group;

    extern __shared__ float shared[];
    float *logits = shared;
    float *scratch = shared + GROUP_SIZE;

    const int32_t valid_count_raw = topk_lens[token];
    const size_t valid_count = valid_count_raw > 0
                                 ? (static_cast<size_t>(valid_count_raw) < topk
                                        ? static_cast<size_t>(valid_count_raw)
                                        : topk)
                                 : 0;
    int32_t cache_index = -1;
    bool valid = key_slot < valid_count;
    if (valid) {
        cache_index = indices[token * topk + key_slot];
        valid = cache_index >= 0
             && static_cast<size_t>(cache_index) < num_cache_tokens;
    }

    float dot = 0.0f;
    if (valid) {
        const auto *cache_entry = kv_cache
                                + static_cast<size_t>(cache_index) * CACHE_STRIDE;
        const auto *latent = cache_entry;
        const auto *scales = reinterpret_cast<const float *>(cache_entry + LATENT_DIM);
        const auto *rope = reinterpret_cast<const __nv_bfloat16 *>(
            cache_entry + LATENT_DIM + 4 * sizeof(float));
        const auto *q = query + (token * num_heads + head) * HEAD_DIM;
        for (size_t column = lane; column < LATENT_DIM; column += LANES_PER_KEY) {
            dot += __bfloat162float(q[column])
                 * fp8_e4m3_decode(latent[column])
                 * scales[column / 128];
        }
        for (size_t column = lane; column < ROPE_DIM; column += LANES_PER_KEY) {
            dot += __bfloat162float(q[LATENT_DIM + column])
                 * __bfloat162float(rope[column]);
        }
    }
    dot += __shfl_xor_sync(0xffffffffu, dot, 1, LANES_PER_KEY);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2, LANES_PER_KEY);
    if (lane == 0) {
        logits[key_in_group] = valid ? dot * softmax_scale : -INFINITY;
    }
    __syncthreads();

    if (thread < GROUP_SIZE) {
        scratch[thread] = logits[thread];
    }
    __syncthreads();
    for (size_t stride = GROUP_SIZE / 2; stride > 0; stride >>= 1) {
        if (thread < stride) {
            scratch[thread] = fmaxf(scratch[thread], scratch[thread + stride]);
        }
        __syncthreads();
    }
    const float group_max = scratch[0];

    if (thread < GROUP_SIZE) {
        const float value = logits[thread];
        const float probability = isfinite(value) && isfinite(group_max)
                                    ? expf(value - group_max)
                                    : 0.0f;
        logits[thread] = probability;
        scratch[thread] = probability;
    }
    __syncthreads();
    for (size_t stride = GROUP_SIZE / 2; stride > 0; stride >>= 1) {
        if (thread < stride) {
            scratch[thread] += scratch[thread + stride];
        }
        __syncthreads();
    }
    const float group_sum = scratch[0];
    const size_t stats_offset = (token * num_heads + head) * groups + group;
    if (thread == 0) {
        group_maxs[stats_offset] = group_max;
        group_sums[stats_offset] = group_sum;
    }

    const size_t partial_base = stats_offset * VALUE_DIM;
    for (size_t value_column = thread; value_column < VALUE_DIM;
         value_column += blockDim.x) {
        float acc = 0.0f;
        if (group_sum > 0.0f) {
            for (size_t key = 0; key < GROUP_SIZE; ++key) {
                const size_t slot = group * GROUP_SIZE + key;
                if (slot >= valid_count) {
                    break;
                }
                const int32_t index = indices[token * topk + slot];
                if (index < 0 || static_cast<size_t>(index) >= num_cache_tokens) {
                    continue;
                }
                const auto *cache_entry = kv_cache
                                        + static_cast<size_t>(index) * CACHE_STRIDE;
                const auto *latent = cache_entry;
                const auto *scales = reinterpret_cast<const float *>(cache_entry + LATENT_DIM);
                acc += (logits[key] / group_sum)
                     * fp8_e4m3_decode(latent[value_column])
                     * scales[value_column / 128];
            }
        }
        partial[partial_base + value_column] = acc;
    }
}

__global__ void fp8SparseMlaReduceKernel(
    __nv_bfloat16 *__restrict__ output,
    const float *__restrict__ partial,
    const float *__restrict__ group_maxs,
    const float *__restrict__ group_sums,
    size_t num_heads,
    size_t groups) {
    const size_t value_tile = blockIdx.x;
    const size_t head = blockIdx.y;
    const size_t token = blockIdx.z;
    const size_t thread = threadIdx.x;

    extern __shared__ float shared[];
    float *max_values = shared;
    float *weights = shared + MAX_GROUPS;
    float *scratch = shared + 2 * MAX_GROUPS;
    const size_t stats_base = (token * num_heads + head) * groups;

    if (thread < MAX_GROUPS) {
        const float value = thread < groups
                              ? group_maxs[stats_base + thread]
                              : -INFINITY;
        max_values[thread] = value;
        scratch[thread] = value;
    }
    __syncthreads();
    for (size_t stride = MAX_GROUPS / 2; stride > 0; stride >>= 1) {
        if (thread < stride) {
            scratch[thread] = fmaxf(scratch[thread], scratch[thread + stride]);
        }
        __syncthreads();
    }
    const float final_max = scratch[0];

    if (thread < MAX_GROUPS) {
        const float weight = thread < groups
                                  && isfinite(max_values[thread])
                                  && isfinite(final_max)
                               ? expf(max_values[thread] - final_max)
                                     * group_sums[stats_base + thread]
                               : 0.0f;
        weights[thread] = weight;
        scratch[thread] = weight;
    }
    __syncthreads();
    for (size_t stride = MAX_GROUPS / 2; stride > 0; stride >>= 1) {
        if (thread < stride) {
            scratch[thread] += scratch[thread + stride];
        }
        __syncthreads();
    }
    const float denominator = scratch[0];

    const size_t value_column = value_tile * blockDim.x + thread;
    if (value_column < VALUE_DIM) {
        float acc = 0.0f;
        for (size_t group = 0; group < groups; ++group) {
            const size_t partial_offset = (stats_base + group) * VALUE_DIM;
            acc += partial[partial_offset + value_column] * weights[group];
        }
        const float value = denominator > 0.0f ? acc / denominator : 0.0f;
        output[(token * num_heads + head) * VALUE_DIM + value_column]
            = __nv_bfloat16(value);
    }
}

}  // namespace fp8_sparse_mla_detail
}  // namespace infini::ops

#endif
