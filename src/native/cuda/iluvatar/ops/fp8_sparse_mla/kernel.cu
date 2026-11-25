#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "native/cuda/iluvatar/ops/fp8_sparse_mla/kernel.cuh"
#include "native/cuda/iluvatar/ops/fp8_sparse_mla/kernel.h"

namespace infini::ops {
using fp8_sparse_mla_detail::GROUP_SIZE;
using fp8_sparse_mla_detail::MAX_GROUPS;
using fp8_sparse_mla_detail::THREADS;
using fp8_sparse_mla_detail::fp8SparseMlaGroupKernel;
using fp8_sparse_mla_detail::fp8SparseMlaReduceKernel;

std::size_t Operator<Fp8SparseMla, Device::Type::kIluvatar, 0>::workspace_size_in_bytes() const {
    const size_t stats = num_tokens_ * num_heads_ * groups_;
    return (stats * kValueDim + 2 * stats) * sizeof(float);
}

void Operator<Fp8SparseMla, Device::Type::kIluvatar, 0>::operator()(const Tensor query, const Tensor kv_cache, const Tensor indices,
                  const Tensor topk_lens, const double scale, Tensor output) const {
    ValidateCallMetadata(query, kv_cache, indices, topk_lens, scale, output);
    const size_t required_workspace = workspace_size_in_bytes();
    void *workspace = workspace_;
    bool owned_workspace = false;
    if (!workspace || workspace_size_in_bytes_ < required_workspace) {
      // The Python binding has no workspace provider; InfiniLM submits a real
      // workspace lease. Fall back to a temporary allocation for standalone use.
      if (cudaMalloc(&workspace, required_workspace) != cudaSuccess) {
        throw std::runtime_error("Iluvatar Fp8SparseMla failed to allocate workspace");
      }
      owned_workspace = true;
    }
    auto *partial = static_cast<float *>(workspace);
    const size_t stats = num_tokens_ * num_heads_ * groups_;
    auto *group_maxs = partial + stats * kValueDim;
    auto *group_sums = group_maxs + stats;
    const auto stream = static_cast<cudaStream_t>(stream_);
    const dim3 group_grid(static_cast<unsigned>(groups_), static_cast<unsigned>(num_heads_),
                          static_cast<unsigned>(num_tokens_));
    fp8SparseMlaGroupKernel<<<group_grid, THREADS, 2 * GROUP_SIZE * sizeof(float), stream>>>(
        partial, group_maxs, group_sums,
        static_cast<const __nv_bfloat16 *>(query.data()),
        static_cast<const std::uint8_t *>(kv_cache.data()),
        static_cast<const int32_t *>(indices.data()),
        static_cast<const int32_t *>(topk_lens.data()), num_heads_, num_cache_tokens_, topk_,
        groups_, static_cast<float>(scale));
    auto status = cudaGetLastError();
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("Iluvatar Fp8SparseMla group kernel failed: ") +
                               cudaGetErrorString(status));
    }
    const dim3 reduce_grid(static_cast<unsigned>((kValueDim + THREADS - 1) / THREADS),
                           static_cast<unsigned>(num_heads_), static_cast<unsigned>(num_tokens_));
    fp8SparseMlaReduceKernel<<<reduce_grid, THREADS, 3 * MAX_GROUPS * sizeof(float), stream>>>(
        static_cast<__nv_bfloat16 *>(output.data()), partial, group_maxs, group_sums, num_heads_,
        groups_);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("Iluvatar Fp8SparseMla reduce kernel failed: ") +
                               cudaGetErrorString(status));
    }
    if (owned_workspace) {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        throw std::runtime_error("Iluvatar Fp8SparseMla failed to synchronize workspace");
      }
      cudaFree(workspace);
    }
}

}  // namespace infini::ops