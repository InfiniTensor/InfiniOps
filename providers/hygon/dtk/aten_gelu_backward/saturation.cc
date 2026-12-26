#include "saturation.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <type_traits>

namespace infini::ops::hygon::gelu_backward {
namespace {
// DTK Torch 2.9 returns NaN when a finite input's FP32 square overflows.
// Preserve NaNs and infinities, including 0 * infinite upstream gradients.
template <class T>
__global__ void repair(const T *grad, const T *input, T *out, unsigned n) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = float(input[i]);
  if (isfinite(x) && fabsf(x) >= 0x1p64f)
    out[i] = T(float(grad[i]) * (x > 0 ? 1.f : 0.f));
}
} // namespace

void repair_saturation(void *stream, const void *grad, const void *input, void *out,
                       unsigned n, bool bf16) {
  constexpr unsigned threads = 256;
  const unsigned blocks = (n + threads - 1) / threads;
  auto launch = [&](auto *dst) {
    using T = std::remove_pointer_t<decltype(dst)>;
    repair<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const T *>(grad), static_cast<const T *>(input), dst, n);
  };
  if (bf16) launch(static_cast<__nv_bfloat16 *>(out));
  else launch(static_cast<float *>(out));
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
} // namespace infini::ops::hygon::gelu_backward
