#include "bias.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace infini::ops::nvidia::cudnn {
namespace {
template <class T>
__global__ void add_bias(T *__restrict__ out, const float *__restrict__ bias,
                         unsigned count, unsigned channels, unsigned plane) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float b = bias[(i / plane) % channels];
  if constexpr (std::is_same_v<T, float4>) {
    const float4 v = out[i];
    out[i] = make_float4(v.x + b, v.y + b, v.z + b, v.w + b);
  } else {
    out[i] += b;
  }
}
} // namespace

void add_channel_bias(cudaStream_t stream, float *output, const float *bias,
                      unsigned count, unsigned channels, unsigned spatial) {
  constexpr unsigned threads = 256;
  // Alignment belongs to this binding, not to the original prepared plan.
  if (spatial % 4 == 0 && reinterpret_cast<std::uintptr_t>(output) % alignof(float4) == 0) {
    add_bias<<<(count / 4 + threads - 1) / threads, threads, 0, stream>>>(
        reinterpret_cast<float4 *>(output), bias, count / 4, channels, spatial / 4);
  } else {
    add_bias<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        output, bias, count, channels, spatial);
  }
  if (cudaPeekAtLastError() != cudaSuccess)
    throw std::runtime_error("failed to submit Conv2d channel bias");
}
} // namespace infini::ops::nvidia::cudnn
