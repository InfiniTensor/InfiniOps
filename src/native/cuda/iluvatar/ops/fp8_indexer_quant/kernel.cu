#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "native/cuda/iluvatar/ops/fp8_indexer_quant/kernel.cuh"
#include "native/cuda/iluvatar/ops/fp8_indexer_quant/kernel.h"

namespace infini::ops {
using fp8_indexer_quant_detail::fp8IndexerQuantKernel;

void Operator<Fp8IndexerQuant, Device::Type::kIluvatar, 0>::operator()(const Tensor q, const Tensor weights, Tensor q_fp8,
                  Tensor weights_fp32) const {
    ValidateCallMetadata(q, weights, q_fp8, weights_fp32);
    const auto head_dim = static_cast<size_t>(q.size(2));
    const auto groups = static_cast<size_t>(q.size(0) * q.size(1));
    size_t threads = 1;
    while (threads < head_dim) threads <<= 1;
    const size_t smem = threads * sizeof(float);
    const auto stream = static_cast<cudaStream_t>(stream_);
    if (q.dtype() == DataType::kFloat16) {
      fp8IndexerQuantKernel<half><<<groups, threads, smem, stream>>>(
          static_cast<std::uint8_t *>(q_fp8.data()),
          static_cast<float *>(weights_fp32.data()),
          static_cast<const half *>(q.data()),
          static_cast<const half *>(weights.data()), head_dim);
    } else {
      fp8IndexerQuantKernel<__nv_bfloat16><<<groups, threads, smem, stream>>>(
          static_cast<std::uint8_t *>(q_fp8.data()),
          static_cast<float *>(weights_fp32.data()),
          static_cast<const __nv_bfloat16 *>(q.data()),
          static_cast<const __nv_bfloat16 *>(weights.data()), head_dim);
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("Iluvatar Fp8IndexerQuant launch failed: ") +
                               cudaGetErrorString(status));
    }
}

}  // namespace infini::ops
