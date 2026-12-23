#ifndef INFINI_OPS_CUDA_GELU_TANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_GELU_TANH_AND_MUL_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "base/gelu_tanh_and_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/gelutanh_infinilm/kernel.cuh"
#include "native/cuda/ops/mul/kernel.cuh"

namespace infini::ops {

namespace gelu_tanh_and_mul_detail {

// 2D-grid vectorized (8 bf16/fp16 per thread, ZERO integer division) fused
// gate+up kernel.
template <Device::Type kDev, typename T>
__global__ void GeluTanhAndMulVec8Kernel(T* __restrict__ out,
                                         const T* __restrict__ input,
                                         std::size_t d_vec) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  const std::size_t col_vec =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col_vec >= d_vec) return;

  const auto* in4 = reinterpret_cast<const uint4*>(input) + row * (2 * d_vec);
  auto* out4 = reinterpret_cast<uint4*>(out) + row * d_vec;

  T g_raw[8], u_raw[8], o_raw[8];
  const uint4 ug = in4[col_vec];
  const uint4 uu = in4[col_vec + d_vec];
  std::memcpy(g_raw, &ug, 16);
  std::memcpy(u_raw, &uu, 16);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const T g = GeluTanhApprox<kDev>(g_raw[e]);
    o_raw[e] = MulOp<kDev>{}(g, u_raw[e]);
  }
  uint4 uo;
  std::memcpy(&uo, o_raw, 16);
  out4[col_vec] = uo;
}

template <Device::Type kDev, typename T>
__global__ void GeluTanhAndMulContiguousKernel(T* __restrict__ out,
                                               const T* __restrict__ input,
                                               std::size_t num_rows,
                                               std::size_t d) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  if (row >= num_rows) return;
  const std::size_t col =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= d) return;
  const T* row_in = input + row * (2 * d);
  const T g = GeluTanhApprox<kDev>(row_in[col]);
  out[row * d + col] = MulOp<kDev>{}(g, row_in[col + d]);
}

template <Device::Type kDev, typename T>
__global__ void GeluTanhAndMulBinaryVec8Kernel(T* __restrict__ out,
                                               const T* __restrict__ gate,
                                               const T* __restrict__ up,
                                               std::size_t vec_count) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const auto* g4 = reinterpret_cast<const uint4*>(gate);
  const auto* u4 = reinterpret_cast<const uint4*>(up);
  auto* o4 = reinterpret_cast<uint4*>(out);
  for (std::size_t i = start; i < vec_count; i += step) {
    T g_raw[8], u_raw[8], o_raw[8];
    const uint4 ug = g4[i];
    const uint4 uu = u4[i];
    std::memcpy(g_raw, &ug, 16);
    std::memcpy(u_raw, &uu, 16);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const T g = GeluTanhApprox<kDev>(g_raw[e]);
      o_raw[e] = MulOp<kDev>{}(g, u_raw[e]);
    }
    uint4 uo;
    std::memcpy(&uo, o_raw, 16);
    o4[i] = uo;
  }
}

template <Device::Type kDev, typename T>
__global__ void GeluTanhAndMulBinaryKernel(T* __restrict__ out,
                                           const T* __restrict__ gate,
                                           const T* __restrict__ up,
                                           std::size_t count) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < count; i += step) {
    const T g = GeluTanhApprox<kDev>(gate[i]);
    out[i] = MulOp<kDev>{}(g, up[i]);
  }
}

}  // namespace gelu_tanh_and_mul_detail

template <typename Backend>
class CudaGeluTanhAndMul : public GeluTanhAndMul {
 public:
  using GeluTanhAndMul::GeluTanhAndMul;

  static bool supports(const Tensor input, Tensor out) {
    if (input.ndim() != out.ndim() || input.dtype() != out.dtype() ||
        input.device() != out.device()) {
      return false;
    }
    if (!input.IsContiguous() || !out.IsContiguous()) return false;
    if (out.ndim() == 0 || input.size(-1) != 2 * out.size(-1)) return false;
    for (Tensor::Size i = 0; i + 1 < out.ndim(); ++i) {
      if (input.size(i) != out.size(i)) return false;
    }
    return input.dtype() == DataType::kFloat32 ||
           input.dtype() == DataType::kFloat16 ||
           input.dtype() == DataType::kBFloat16;
  }

  static bool supports(const Tensor gate, const Tensor up, Tensor out) {
    if (gate.shape() != up.shape() || gate.shape() != out.shape() ||
        gate.dtype() != up.dtype() || gate.dtype() != out.dtype() ||
        gate.device() != up.device() || gate.device() != out.device()) {
      return false;
    }
    if (!gate.IsContiguous() || !up.IsContiguous() || !out.IsContiguous()) {
      return false;
    }
    return gate.dtype() == DataType::kFloat32 ||
           gate.dtype() == DataType::kFloat16 ||
           gate.dtype() == DataType::kBFloat16;
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (output_size_ == 0 || hidden_size_ == 0) return;
    assert(input.IsContiguous() && out.IsContiguous());
    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const std::size_t num_rows = output_size_ / hidden_size_;
    const bool vec8_ok =
        (input_type_ == DataType::kBFloat16 ||
         input_type_ == DataType::kFloat16) &&
        ((hidden_size_ & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(input.data()) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out.data()) & 15u) == 0u);
    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(input_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr unsigned kThreads = 256;
          if constexpr (sizeof(T) == 2) {
            if (vec8_ok && num_rows <= 65535) {
              const std::size_t d_vec = hidden_size_ / 8;
              dim3 grid(
                  static_cast<unsigned>((d_vec + kThreads - 1) / kThreads),
                  static_cast<unsigned>(num_rows));
              gelu_tanh_and_mul_detail::GeluTanhAndMulVec8Kernel<
                  Backend::kDeviceType, T><<<grid, kThreads, 0, stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(input.data()), d_vec);
              return;
            }
          }
          dim3 grid(
              static_cast<unsigned>((hidden_size_ + kThreads - 1) / kThreads),
              static_cast<unsigned>(num_rows));
          gelu_tanh_and_mul_detail::GeluTanhAndMulContiguousKernel<
              Backend::kDeviceType, T><<<grid, kThreads, 0, stream>>>(
              reinterpret_cast<T*>(out.data()),
              reinterpret_cast<const T*>(input.data()), num_rows, hidden_size_);
        },
        "CudaGeluTanhAndMul::operator()");
  }

  void operator()(const Tensor gate, const Tensor up,
                  Tensor out) const override {
    if (output_size_ == 0) return;
    assert(gate.IsContiguous() && up.IsContiguous() && out.IsContiguous());
    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const bool vec8_ok =
        (input_type_ == DataType::kBFloat16 ||
         input_type_ == DataType::kFloat16) &&
        ((output_size_ & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(gate.data()) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(up.data()) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out.data()) & 15u) == 0u);
    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(input_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr unsigned kThreads = 256;
          if constexpr (sizeof(T) == 2) {
            if (vec8_ok) {
              const std::size_t vc = output_size_ / 8;
              const auto blocks = static_cast<unsigned>(
                  std::min<std::size_t>((vc - 1) / kThreads + 1, 65535));
              gelu_tanh_and_mul_detail::GeluTanhAndMulBinaryVec8Kernel<
                  Backend::kDeviceType, T><<<blocks, kThreads, 0, stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(gate.data()),
                  reinterpret_cast<const T*>(up.data()), vc);
              return;
            }
          }
          const auto blocks = static_cast<unsigned>(
              std::min<std::size_t>((output_size_ - 1) / kThreads + 1, 65535));
          gelu_tanh_and_mul_detail::GeluTanhAndMulBinaryKernel<
              Backend::kDeviceType, T><<<blocks, kThreads, 0, stream>>>(
              reinterpret_cast<T*>(out.data()),
              reinterpret_cast<const T*>(gate.data()),
              reinterpret_cast<const T*>(up.data()), output_size_);
        },
        "CudaGeluTanhAndMul::operator()(gate, up, out)");
  }
};

}  // namespace infini::ops

#endif
