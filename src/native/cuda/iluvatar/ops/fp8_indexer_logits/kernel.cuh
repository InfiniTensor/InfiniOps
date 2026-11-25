#ifndef INFINI_OPS_ILUVATAR_FP8_INDEXER_LOGITS_KERNEL_CUH_
#define INFINI_OPS_ILUVATAR_FP8_INDEXER_LOGITS_KERNEL_CUH_

#include <cuda_runtime_api.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

#include "native/cuda/iluvatar/ops/common/fp8_utils.cuh"

namespace infini::ops {
namespace fp8_indexer_logits_detail {
using fp8_utils::fp8_e4m3_decode;
using fp8_utils::fp8_e4m3_encode;

constexpr size_t THREADS = 256;
template <size_t LANES_PER_KEY>
__global__ void fp8IndexerLogitsKernel(
    float *__restrict__ logits,
    const uint8_t *__restrict__ q_fp8,
    const uint8_t *__restrict__ kv_cache,
    const int32_t *__restrict__ block_tables,
    const float *__restrict__ weights_fp32,
    const int64_t *__restrict__ positions,
    const int32_t *__restrict__ request_ids,
    size_t num_heads,
    size_t head_dim,
    size_t num_cache_blocks,
    size_t block_size,
    size_t cache_stride,
    size_t num_requests,
    size_t max_blocks_per_request,
    size_t max_context_len) {
    const size_t token = blockIdx.x;
    constexpr size_t KEYS_PER_TILE = THREADS / LANES_PER_KEY;
    const size_t tiles_per_block = (block_size + KEYS_PER_TILE - 1) / KEYS_PER_TILE;
    const size_t tile_in_block = blockIdx.y % tiles_per_block;
    const size_t logical_block = blockIdx.y / tiles_per_block;
    const size_t lane = threadIdx.x % LANES_PER_KEY;
    const size_t key_in_block = tile_in_block * KEYS_PER_TILE
                              + threadIdx.x / LANES_PER_KEY;

    extern __shared__ uint8_t shared_bytes[];
    auto *shared_q = shared_bytes;
    auto *shared_weights = reinterpret_cast<float *>(
        shared_bytes + num_heads * head_dim);
    const size_t q_base = token * num_heads * head_dim;
    for (size_t i = threadIdx.x; i < num_heads * head_dim; i += blockDim.x) {
        shared_q[i] = q_fp8[q_base + i];
    }
    for (size_t i = threadIdx.x; i < num_heads; i += blockDim.x) {
        shared_weights[i] = weights_fp32[token * num_heads + i];
    }
    __syncthreads();

    const int64_t position = positions[token];
    const int32_t request = request_ids[token];
    const size_t key_position = logical_block * block_size + key_in_block;
    bool valid = key_in_block < block_size
              && key_position < max_context_len
              && position >= 0
              && key_position <= static_cast<size_t>(position)
              && request >= 0
              && static_cast<size_t>(request) < num_requests
              && logical_block < max_blocks_per_request;
    int32_t physical_block = -1;
    if (valid) {
        physical_block = block_tables[static_cast<size_t>(request) * max_blocks_per_request + logical_block];
        valid = physical_block >= 0
             && static_cast<size_t>(physical_block) < num_cache_blocks;
    }

    const uint8_t *cache_block = valid
                                   ? kv_cache
                                         + static_cast<size_t>(physical_block) * block_size * cache_stride
                                   : nullptr;
    const auto *key = valid
                        ? cache_block + key_in_block * head_dim
                        : nullptr;
    const float key_scale = valid
                              ? *reinterpret_cast<const float *>(
                                  cache_block + block_size * head_dim
                                  + key_in_block * sizeof(float))
                              : 0.0f;
    float acc = 0.0f;
    for (size_t head = 0; head < num_heads; ++head) {
        float dot = 0.0f;
        if (valid) {
            const auto *query = shared_q + head * head_dim;
            for (size_t column = lane; column < head_dim; column += LANES_PER_KEY) {
                dot += fp8_e4m3_decode(query[column])
                     * fp8_e4m3_decode(key[column]);
            }
        }
        // Every thread named by the full-warp mask must execute the shuffle,
        // including invalid keys in a partial tile and graph-padding requests.
        for (size_t offset = 1; offset < LANES_PER_KEY; offset <<= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, offset, LANES_PER_KEY);
        }
        if (valid && lane == 0) {
            acc += fmaxf(dot * key_scale, 0.0f) * shared_weights[head];
        }
    }
    if (lane == 0 && key_position < max_context_len) {
        logits[token * max_context_len + key_position] = valid
                                                           ? acc
                                                           : -INFINITY;
    }
}

}  // namespace fp8_indexer_logits_detail
}  // namespace infini::ops

#endif
