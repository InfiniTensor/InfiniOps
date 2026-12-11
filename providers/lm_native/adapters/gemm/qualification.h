#pragma once
#include <infini/ops/runtime.h>
#include <base/gemm.h>

#include <cstdint>
#include <limits>
#include <optional>

namespace infini::ops::compat::native_qualification {
inline GemmConfig gemm_config_v1(bool full_fp32) {
  using Precision = GemmConfig::Fp32Precision;
  return GemmConfig(full_fp32 ? Precision::FullFp32 : Precision::DefaultFast);
}

inline bool gemm_blas_layout(const Tensor &tensor) {
  constexpr auto limit = std::numeric_limits<int32_t>::max();
  const auto rows = tensor.size(-2);
  const auto cols = tensor.size(-1);
  const auto row_stride = tensor.stride(-2);
  const auto col_stride = tensor.stride(-1);
  if (rows > limit || cols > limit || row_stride > limit || col_stride > limit ||
      (tensor.ndim() == 3 && tensor.size(0) > limit))
    return false;
  return col_stride == 1 ? row_stride >= static_cast<Tensor::Stride>(cols)
                         : row_stride == 1 && col_stride >= static_cast<Tensor::Stride>(rows);
}

INFINIOPS_INTERNAL inline Support gemm_v1(
    const Context &ctx, const Tensor &a, const Tensor &b, const Tensor &y,
    std::optional<float>, std::optional<int>, std::optional<int>, bool) {
  // The pinned CPU implementation reads both operands using the output type.
  // cuBLAS qualification here covers the homogeneous types of the frozen LM.
  if (a.dtype() != y.dtype() || b.dtype() != y.dtype())
    return Support::No("pinned GEMM requires matching operand and output dtypes");
  if (ctx.device.type() == Device::Type::kCpu) {
    if (ctx.device.index() != 0 || ctx.stream)
      return Support::No("pinned CPU GEMM requires device 0 and null stream");
    return Support::Yes();
  }
  if (ctx.device.type() != Device::Type::kNvidia || y.dtype() == DataType::kFloat64)
    return Support::No("pinned GEMM dtype/device combination is unavailable");
  if (!gemm_blas_layout(a) || !gemm_blas_layout(b) || !gemm_blas_layout(y))
    return Support::No("pinned NVIDIA GEMM requires BLAS matrix strides and 32-bit launch dimensions");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
