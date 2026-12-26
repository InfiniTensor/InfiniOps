#pragma once
#include "../training_backend.h"
#include <infini/ops/contracts/softmax_backward.h>

namespace infini::ops::metax::softmax_backward {

inline bool use_rows(const Tensor &y) {
  const auto width = y.size(y.ndim() - 1);
  return (y.dtype() == DataType::kBFloat16 || y.dtype() == DataType::kFloat32) &&
         ((width >= 256 && width <= 1025) || width == 4096);
}

// For multi-wave rows each wave contributes one partial
// and all waves independently finish the same butterfly reduction.
template<unsigned Threads, class Real>
__device__ __forceinline__ Real sum(Real value) {
  constexpr unsigned lanes = 64, waves = Threads / lanes;
  static_assert(Threads % lanes == 0 && waves <= lanes && !(waves & (waves - 1)));
#pragma unroll
  for (int step = lanes / 2; step; step /= 2)
    value += __shfl_xor_sync(~0ULL, value, step, lanes);
  if constexpr (waves > 1) {
    __shared__ Real partial[waves];
    if (threadIdx.x % lanes == 0) partial[threadIdx.x / lanes] = value;
    __syncthreads();
    value = partial[threadIdx.x % waves];
#pragma unroll
    for (int step = waves / 2; step; step /= 2)
      value += __shfl_xor_sync(~0ULL, value, step, lanes);
  }
  return value;
}

template<class T, unsigned Threads, unsigned Items, bool Full>
__global__ void backward(const T *grad, const T *saved, T *out, unsigned rows, unsigned width) {
  const unsigned row = blockIdx.y * gridDim.x + blockIdx.x;
  if (row >= rows) return;
  const unsigned base = row * width;
  float dy[Items], y[Items], dot = 0.f;
#pragma unroll
  for (unsigned i = 0; i < Items; ++i) {
    const unsigned col = threadIdx.x + i * Threads;
    if (Full || col < width) {
      dy[i] = float(grad[base + col]);
      y[i] = float(saved[base + col]);
      dot += y[i] * dy[i];
    }
  }
  dot = sum<Threads>(dot);
  // When the dot approaches the FP32 range limit, subtraction can overflow
  // even for a representable final gradient. The branch is block-uniform.
  // Also recompute nonfinite sums in case they arose from finite products.
  if (!(dot >= -0x1p100f && dot <= 0x1p100f)) {
    // Reload only exceptional rows to avoid keeping an additional unrolled
    // copy of the row live in registers during the FP64 reduction.
    double wide = 0.;
#pragma unroll 1
    for (unsigned j = threadIdx.x; j < width; j += Threads)
      wide += double(float(saved[base + j])) * float(grad[base + j]);
    wide = sum<Threads>(wide);
#pragma unroll 1
    for (unsigned j = threadIdx.x; j < width; j += Threads) {
      const double delta = float(grad[base + j]) - wide;
      out[base + j] = T(float(float(saved[base + j]) * delta));
    }
    return;
  }
#pragma unroll
  for (unsigned i = 0; i < Items; ++i) {
    const unsigned col = threadIdx.x + i * Threads;
    if (Full || col < width) out[base + col] = T(y[i] * (dy[i] - dot));
  }
}

template<class T>
void launch(const contracts::SoftmaxBackward::Args &a, mcStream_t stream) {
  // supports() bounds numel by INT_MAX. Split the grid for 16*4096 rows.
  const unsigned width = a.output.size(a.output.ndim() - 1);
  const unsigned rows = a.output.numel() / width;
  const unsigned height = (rows + 65534) / 65535;
  const dim3 grid((rows + height - 1) / height, height);
  const auto *grad = static_cast<const T *>(a.grad_output.data());
  const auto *saved = static_cast<const T *>(a.output.data());
  auto *out = static_cast<T *>(const_cast<void *>(a.grad_input.data()));
  if (width == 4096)
    backward<T, 256, 16, true><<<grid, 256, 0, stream>>>(grad, saved, out, rows, width);
  else if (width <= 384)
    backward<T, 64, 6, false><<<grid, 64, 0, stream>>>(grad, saved, out, rows, width);
  else if (width <= 640)
    backward<T, 64, 10, false><<<grid, 64, 0, stream>>>(grad, saved, out, rows, width);
  else
    backward<T, 128, 9, false><<<grid, 128, 0, stream>>>(grad, saved, out, rows, width);
  metax_training::Backend::check_launch();
}
} // namespace infini::ops::metax::softmax_backward
