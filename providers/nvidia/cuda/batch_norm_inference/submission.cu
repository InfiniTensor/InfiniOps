#include "submission.h"
#include <stdexcept>

namespace {
__global__ void batch_norm(const float *x, const float *mean, const float *variance,
                           const float *scale, const float *bias, float *out,
                           std::size_t count, std::size_t channels, std::size_t spatial,
                           float epsilon) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto c = (i / spatial) % channels;
  float value = (x[i] - mean[c]) / sqrtf(variance[c] + epsilon);
  if (scale) value *= scale[c];
  if (bias) value += bias[c];
  out[i] = value;
}
}

void batch_norm_launch(const float *input, const float *mean, const float *variance,
                       const float *scale, const float *bias, float *out,
                       std::size_t count, std::size_t channels, std::size_t spatial,
                       float epsilon, cudaStream_t stream) {
  batch_norm<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
      input, mean, variance, scale, bias, out, count, channels, spatial, epsilon);
  if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("CUDA BatchNormInference launch failed");
}
