#pragma once

#include "submission.h"
#include "qkv.cuh"
#include <infini/ops/contracts/gemm.h>

namespace infini::ops::hygon {

// DTK 26.04 on gfx936. The compact forward and gradient layouts require
// different reductions. The plan binds shape and strides, not addresses.
inline bool can_use_square(const contracts::Gemm::Args &a,
                           const contracts::Gemm::Attrs &v, int owner) {
  if (a.y.dtype() != DataType::kBFloat16 || a.y.ndim() != 2 || a.a.ndim() != 2 ||
      a.b.ndim() != 2 || v.trans_a.value_or(0) || v.trans_b.value_or(0) ||
      v.alpha.value_or(1.f) != 1.f || a.y.size(1) != 1152 || a.a.size(1) != 1152 ||
      (a.y.size(0) != 4096 && a.y.size(0) != 2048 && a.y.size(0) != 1024))
    return false;
  if (a.b.dtype() != DataType::kBFloat16 ||
      !((a.b.stride(0) == 1 && a.b.stride(1) == 1152) ||
        (a.b.stride(0) == 1152 && a.b.stride(1) == 1)))
    return false;
  for (const auto *t : {&a.a, &a.y})
    if (t->dtype() != DataType::kBFloat16 || t->stride(0) != 1152 || t->stride(1) != 1)
      return false;
  cudaDeviceProp props{};
  if (cudaGetDeviceProperties(&props, owner) != cudaSuccess || props.warpSize != 64 ||
      props.sharedMemPerBlock < 32768 || props.maxThreadsPerBlock < 256)
    return false;
  const auto *arch = std::strstr(props.name, "gfx936");
  return arch && (arch[6] == ':' || arch[6] == '\0');
}

inline bool square_bindings(const contracts::Gemm::Args &a) {
  const auto x = reinterpret_cast<std::uintptr_t>(a.a.data());
  const auto w = reinterpret_cast<std::uintptr_t>(a.b.data());
  const auto y = reinterpret_cast<std::uintptr_t>(a.y.data());
  return (x | w | y) % 16 == 0 &&
         (x < w ? w - x >= a.a.numel() * sizeof(std::uint16_t)
                : x - w >= a.b.numel() * sizeof(std::uint16_t));
}

struct SquareStore {
  __nv_bfloat16 *y;
  __device__ void operator()(int row, int col, float value) const {
    y[row * 1152 + col] = __float2bfloat16_rn(value);
  }
};

inline void submit_square(cublasHandle_t handle, const contracts::Gemm::Args &a,
                          cudaStream_t stream) {
  if (a.b.stride(0) == 1) {
    const auto *x = static_cast<const QkvPack *>(a.a.data());
    const auto *w = static_cast<const QkvPack *>(a.b.data());
    auto *y = static_cast<__nv_bfloat16 *>(const_cast<void *>(a.y.data()));
    const int rows = a.y.size(0);
    const dim3 grid(rows / 64, 1152 / 64);
    qkv_projection<1, true, true><<<grid, 256, 0, stream>>>(x, w, SquareStore{y}, rows);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("launching square GEMM: ") + cudaGetErrorString(status));
    return;
  }
  // Keep the full K reduction. At 2048 columns DTK changes accumulation order.
  constexpr int width = 1024, k = 1152;
  const float one = 1.f, zero = 0.f;
  const auto *x = static_cast<const std::uint16_t *>(a.a.data());
  auto *y = static_cast<std::uint16_t *>(const_cast<void *>(a.y.data()));
  for (std::size_t i = 0; i < a.y.size(0); i += width)
    check_gemm_status(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, k, width, k, &one,
        a.b.data(), CUDA_R_16BF, k, 0, x + i * k, CUDA_R_16BF, k, 0, &zero,
        y + i * k, CUDA_R_16BF, k, 0, 1, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP), "submitting square GEMM");
}
} // namespace infini::ops::hygon
