#include <cuda_runtime.h>
#include "../../../common/cuda_style/batch_norm/backward.cuh"

namespace infini::ops::hygon {
void batch_norm_gradients(void *stream, const contracts::BatchNormBackwardV2::Args &args) {
  if (args.grad_input)
    cuda_style::batch_norm::launch<true>(static_cast<cudaStream_t>(stream), args);
  else
    cuda_style::batch_norm::launch<false>(static_cast<cudaStream_t>(stream), args);
  if (const auto error = cudaPeekAtLastError(); error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace infini::ops::hygon
