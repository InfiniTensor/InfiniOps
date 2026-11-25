#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "native/cuda/iluvatar/ops/fused_fp8_indexer/kernel.cuh"
#include "native/cuda/iluvatar/ops/fused_fp8_indexer/kernel.h"

namespace infini::ops {
using fused_fp8_indexer_detail::fusedFp8IndexerKernel;

void Operator<FusedFp8Indexer, Device::Type::kIluvatar, 0>::operator()(const Tensor q_raw, const Tensor k_weights, const Tensor norm_weight,
                  const Tensor norm_bias, const Tensor positions, const Tensor cos_sin_cache,
                  const Tensor slot_mapping, const int64_t rope_dim, const double eps,
                  const double weights_scale, Tensor q_fp8, Tensor weights_fp32,
                  Tensor k_cache) const {
    ValidateCallMetadata(q_raw, k_weights, norm_weight, norm_bias, positions, cos_sin_cache,
                         slot_mapping, rope_dim, eps, weights_scale, q_fp8, weights_fp32, k_cache);
    const auto num_tokens = static_cast<size_t>(q_raw.size(0));
    const auto num_heads = static_cast<size_t>(q_raw.size(1));
    const auto head_dim = static_cast<size_t>(q_raw.size(2));
    const auto blocks = num_tokens * (num_heads + 1);
    const size_t smem = 2 * head_dim * sizeof(float);
    const auto stream = static_cast<cudaStream_t>(stream_);
    const auto launch = [&](auto type_tag) {
      using T = decltype(type_tag);
      fusedFp8IndexerKernel<T><<<blocks, head_dim, smem, stream>>>(
          static_cast<std::uint8_t *>(q_fp8.data()),
          static_cast<float *>(weights_fp32.data()),
          static_cast<std::uint8_t *>(k_cache.data()),
          static_cast<const T *>(q_raw.data()),
          static_cast<const T *>(k_weights.data()),
          static_cast<const T *>(norm_weight.data()),
          static_cast<const T *>(norm_bias.data()),
          static_cast<const int64_t *>(positions.data()),
          static_cast<const T *>(cos_sin_cache.data()),
          static_cast<const int64_t *>(slot_mapping.data()),
          num_heads, head_dim, static_cast<size_t>(rope_dim),
          static_cast<size_t>(k_cache.size(0)), static_cast<size_t>(k_cache.size(1)),
          static_cast<size_t>(k_cache.size(2)),
          static_cast<size_t>(cos_sin_cache.size(0)), static_cast<float>(eps),
          static_cast<float>(weights_scale));
    };
    if (q_raw.dtype() == DataType::kFloat16) {
      launch(half{});
    } else {
      launch(__nv_bfloat16{});
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("Iluvatar FusedFp8Indexer launch failed: ") +
                               cudaGetErrorString(status));
    }
}

}  // namespace infini::ops
