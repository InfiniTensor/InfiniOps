#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>

#include "native/cuda/nvidia/ops/per_channel_quant_i8/kernel.h"
#include "native/cuda/ops/per_channel_quant_i8/kernel.cuh"
namespace infini::ops::nvidia_per_channel_i8_detail {
using per_channel_i8_detail::Kernel;
void Launch(const void* x, std::int8_t* p, float* scale, DataType dtype,
            std::size_t rows, std::size_t k, cudaStream_t stream) {
  if (!rows) return;
  const unsigned blocks = unsigned(std::min<std::size_t>(rows, 65535));
  switch (dtype) {
    case DataType::kFloat16:
      Kernel<<<blocks, 256, 0, stream>>>(static_cast<const __half*>(x), p,
                                         scale, rows, k);
      break;
    case DataType::kBFloat16:
      Kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                         p, scale, rows, k);
      break;
    case DataType::kFloat32:
      Kernel<<<blocks, 256, 0, stream>>>(static_cast<const float*>(x), p, scale,
                                         rows, k);
      break;
    default:
      throw std::invalid_argument("unsupported per-channel INT8 dtype");
  }
  const auto error = cudaGetLastError();
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}  // namespace infini::ops::nvidia_per_channel_i8_detail
