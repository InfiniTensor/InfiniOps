#pragma once

#include <climits>
#include <limits>
#include <stdexcept>

#include "base/sinkhorn_iterations.h"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/binary_view.h"

namespace infini::ops {
namespace sinkhorn_iterations_detail {

constexpr int kThreads = 64;

template <int Step>
__device__ __forceinline__ void Normalize(float* p, float eps) {
  // For contiguous [N,4,4], ATen reduces a row across four lanes
  // (shuffle offsets 2, 1), but folds a strided column in one thread.
  const float a = p[0], b = p[Step], c = p[2 * Step], d = p[3 * Step];
  const float sum = Step == 1 ? (a + c) + (b + d) : ((a + b) + c) + d;
  const float denom = sum + eps;
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i * Step] /= denom;
}

// One thread owns one matrix, including all reductions.
static __global__ void Kernel(float* out, const float* input, int64_t n,
                              float eps, int iterations) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float a[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) a[j] = input[16 * i + j];
  for (int k = 0; k < iterations; ++k) {
    if (k) {
#pragma unroll
      for (int r = 0; r < 4; ++r) Normalize<1>(a + 4 * r, eps);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) Normalize<4>(a + c, eps);
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) out[16 * i + j] = a[j];
}

}  // namespace sinkhorn_iterations_detail

template <>
class Operator<SinkhornIterations, Device::Type::kIluvatar, 0>
    : public SinkhornIterations {
 public:
  using SinkhornIterations::SinkhornIterations;

  static bool supports(Tensor out, const Tensor input, float eps,
                       int64_t iterations) {
    return out.device().type() == Device::Type::kIluvatar &&
           input.device() == out.device() &&
           out.dtype() == DataType::kFloat32 && input.dtype() == out.dtype() &&
           out.ndim() == 3 && out.size(1) == 4 && out.size(2) == 4 &&
           input.shape() == out.shape() &&
           out.size(0) <=
               int64_t(INT_MAX) * sinkhorn_iterations_detail::kThreads &&
           out.IsContiguous() && input.IsContiguous() &&
           eps >= std::numeric_limits<float>::min() && eps <= 1 &&
           iterations > 0 && iterations <= INT_MAX;
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor out, const Tensor input, float eps,
                  int64_t iterations) const override {
    if (!supports(out, input, eps, iterations))
      throw std::invalid_argument(
          "Invalid Iluvatar SinkhornIterations operands.");
    const int64_t n = out.size(0);
    if (!n) return;
    const auto valid = [](const Tensor t) {
      return t.data() &&
             reinterpret_cast<uintptr_t>(t.data()) % alignof(float) == 0;
    };
    const size_t bytes = n * 16 * sizeof(float);
    int current = -1;
    if (!valid(out) || !valid(input) ||
        cuda_binary_view::Overlaps(out, bytes, input, bytes) ||
        cudaGetDevice(&current) != cudaSuccess ||
        current != out.device().index())
      throw std::invalid_argument(
          "Invalid SinkhornIterations device or buffers.");

    constexpr int threads = sinkhorn_iterations_detail::kThreads;
    sinkhorn_iterations_detail::Kernel<<<1 + (n - 1) / threads, threads, 0,
                                         static_cast<cudaStream_t>(stream_)>>>(
        static_cast<float*>(out.data()),
        static_cast<const float*>(input.data()), n, eps,
        static_cast<int>(iterations));
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }
};

}  // namespace infini::ops
