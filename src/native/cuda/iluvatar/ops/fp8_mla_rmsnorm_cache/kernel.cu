#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "native/cuda/iluvatar/ops/fp8_mla_rmsnorm_cache/kernel.cuh"
#include "native/cuda/iluvatar/ops/fp8_mla_rmsnorm_cache/kernel.h"

namespace infini::ops {
using fp8_mla_rmsnorm_cache_detail::fp8MlaRmsnormCacheKernel;
using fp8_mla_rmsnorm_cache_detail::LATENT_DIM;

void Operator<Fp8MlaRmsnormCache, Device::Type::kIluvatar, 0>::operator()(
    const Tensor compressed_kv, const Tensor norm_weight, const Tensor rope,
    const Tensor slot_mapping, const double eps, Tensor cache,
    std::optional<Tensor> vendor_cache) const {
  ValidateCallMetadata(compressed_kv, norm_weight, rope, slot_mapping, eps,
                       cache, vendor_cache);
  const auto num_tokens = static_cast<size_t>(compressed_kv.size(0));
  const auto stream = static_cast<cudaStream_t>(stream_);
  // Cap the grid: >2048 concurrent 512-thread blocks on BI-V150 (16 SM) makes
  // shared-memory reductions non-deterministic. Grid-stride keeps every block
  // under the verified-deterministic residency bound.
  const size_t grid_blocks = num_tokens < 2048 ? num_tokens : 2048;
  fp8MlaRmsnormCacheKernel<<<grid_blocks, LATENT_DIM,
                             LATENT_DIM * sizeof(float), stream>>>(
      static_cast<std::uint8_t*>(cache.data()),
      vendor_cache ? static_cast<__nv_bfloat16*>(vendor_cache->data())
                   : nullptr,
      static_cast<const __nv_bfloat16*>(compressed_kv.data()),
      static_cast<const __nv_bfloat16*>(norm_weight.data()),
      static_cast<const __nv_bfloat16*>(rope.data()),
      static_cast<const int64_t*>(slot_mapping.data()),
      static_cast<size_t>(compressed_kv.stride(0)),
      static_cast<size_t>(rope.stride(0)),
      static_cast<size_t>(cache.size(0) * cache.size(1)), num_tokens,
      static_cast<float>(eps));
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("Iluvatar Fp8MlaRmsnormCache launch failed: ") +
        cudaGetErrorString(status));
  }
}

}  // namespace infini::ops
