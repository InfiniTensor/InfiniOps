// Parameter gradients need only channel reductions. Keep cuDNN for dense
// tensors and address arbitrary valid strides here without staged NCHW copies.
#include <infini/ops/contracts/batch_norm_backward_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>

#include "../../../common/cuda_style/batch_norm/backward.cuh"

namespace infini::ops::nvidia {
void parameter_gradients(const Context &context, const contracts::BatchNormBackwardV2::Args &a) {
  if (!a.grad_weight && !a.grad_bias) return;
  cuda_style::batch_norm::launch<false>(static_cast<cudaStream_t>(context.stream), a);
  if (const auto error = cudaPeekAtLastError(); error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace infini::ops::nvidia
