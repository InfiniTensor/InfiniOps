#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "native/cuda/iluvatar/ops/fp8_indexer_logits/kernel.cuh"
#include "native/cuda/iluvatar/ops/fp8_indexer_logits/kernel.h"

namespace infini::ops {
using fp8_indexer_logits_detail::THREADS;
using fp8_indexer_logits_detail::fp8IndexerLogitsKernel;

void Operator<Fp8IndexerLogits, Device::Type::kIluvatar, 0>::operator()(const Tensor q_fp8, const Tensor kv_cache, const Tensor block_tables,
                  const Tensor weights_fp32, const Tensor positions,
                  const Tensor request_ids, Tensor logits) const {
    ValidateCallMetadata(q_fp8, kv_cache, block_tables, weights_fp32, positions, request_ids, logits);
    const size_t num_tokens = q_fp8.size(0);
    const size_t num_heads = q_fp8.size(1);
    const size_t head_dim = q_fp8.size(2);
    const size_t block_size = kv_cache.size(1);
    const size_t cache_stride = kv_cache.size(2);
    const size_t num_cache_blocks = kv_cache.size(0);
    const size_t max_blocks = block_tables.size(1);
    const size_t max_context_len = logits.size(1);
    const size_t num_requests = block_tables.size(0);
    const bool use_wide_decode = num_tokens == num_requests && num_tokens <= 8;
    const size_t lanes = use_wide_decode ? 8 : 4;
    const size_t keys_per_tile = THREADS / lanes;
    const size_t tiles_per_block = (block_size + keys_per_tile - 1) / keys_per_tile;
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>((max_context_len + block_size - 1) / block_size * tiles_per_block));
    const size_t smem = num_heads * head_dim + num_heads * sizeof(float);
    const auto stream = static_cast<cudaStream_t>(stream_);
    if (use_wide_decode) {
      fp8IndexerLogitsKernel<8><<<grid, THREADS, smem, stream>>>(
          static_cast<float *>(logits.data()), static_cast<const std::uint8_t *>(q_fp8.data()),
          static_cast<const std::uint8_t *>(kv_cache.data()),
          static_cast<const int32_t *>(block_tables.data()),
          static_cast<const float *>(weights_fp32.data()),
          static_cast<const int64_t *>(positions.data()),
          static_cast<const int32_t *>(request_ids.data()), num_heads, head_dim,
          num_cache_blocks, block_size, cache_stride, num_requests, max_blocks, max_context_len);
    } else {
      fp8IndexerLogitsKernel<4><<<grid, THREADS, smem, stream>>>(
          static_cast<float *>(logits.data()), static_cast<const std::uint8_t *>(q_fp8.data()),
          static_cast<const std::uint8_t *>(kv_cache.data()),
          static_cast<const int32_t *>(block_tables.data()),
          static_cast<const float *>(weights_fp32.data()),
          static_cast<const int64_t *>(positions.data()),
          static_cast<const int32_t *>(request_ids.data()), num_heads, head_dim,
          num_cache_blocks, block_size, cache_stride, num_requests, max_blocks, max_context_len);
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("Iluvatar Fp8IndexerLogits launch failed: ") +
                               cudaGetErrorString(status));
    }
}

}  // namespace infini::ops
