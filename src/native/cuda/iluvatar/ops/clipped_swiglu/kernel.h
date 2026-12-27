#pragma once

#include <climits>
#include <cmath>
#include <stdexcept>

#include "base/clipped_swiglu.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/binary_view.h"

namespace infini::ops {

static __global__ void ClippedSwigluKernel(__nv_bfloat16* out,
                                           const __nv_bfloat16* gate,
                                           const __nv_bfloat16* up, int n,
                                           float limit) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = __bfloat162float(gate[i]);
  float u = __bfloat162float(up[i]);
  // Ordered comparisons preserve NaNs. Only up has a lower bound.
  g = g > limit ? limit : g;
  u = u < -limit ? -limit : (u > limit ? limit : u);
  out[i] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
}

template <>
class Operator<ClippedSwiglu, Device::Type::kIluvatar, 0>
    : public ClippedSwiglu {
 public:
  using ClippedSwiglu::ClippedSwiglu;

  static bool supports(Tensor out, const Tensor gate, const Tensor up,
                       float limit) {
    return out.device().type() == Device::Type::kIluvatar &&
           gate.device() == out.device() && up.device() == out.device() &&
           out.dtype() == DataType::kBFloat16 && gate.dtype() == out.dtype() &&
           up.dtype() == out.dtype() && out.ndim() == 2 &&
           gate.shape() == out.shape() && up.shape() == out.shape() &&
           (!out.size(1) || out.size(0) <= INT_MAX / out.size(1)) &&
           out.IsContiguous() && gate.IsContiguous() && up.IsContiguous() &&
           limit > 0 && std::isfinite(limit);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor out, const Tensor gate, const Tensor up,
                  float limit) const override {
    if (!supports(out, gate, up, limit))
      throw std::invalid_argument("Invalid Iluvatar ClippedSwiglu operands.");
    const int n = out.numel();
    if (!n) return;
    using T = __nv_bfloat16;
    const size_t bytes = n * sizeof(T);
    const auto valid = [](const Tensor t) {
      return t.data() &&
             reinterpret_cast<uintptr_t>(t.data()) % alignof(T) == 0;
    };
    int current = -1;
    if (!valid(out) || !valid(gate) || !valid(up) ||
        cuda_binary_view::Overlaps(out, bytes, gate, bytes) ||
        cuda_binary_view::Overlaps(out, bytes, up, bytes) ||
        cudaGetDevice(&current) != cudaSuccess ||
        current != out.device().index())
      throw std::invalid_argument("Invalid ClippedSwiglu device or buffers.");

    constexpr int threads = 256;
    ClippedSwigluKernel<<<1 + (n - 1) / threads, threads, 0,
                          static_cast<cudaStream_t>(stream_)>>>(
        static_cast<T*>(out.data()), static_cast<const T*>(gate.data()),
        static_cast<const T*>(up.data()), n, limit);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }
};

}  // namespace infini::ops
