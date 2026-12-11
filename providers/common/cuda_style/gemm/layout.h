#pragma once

#include <infini/ops/contracts/gemm.h>

#include <limits>

namespace infini::ops::cuda_style {
inline bool fits_gemm_layout(const Tensor &matrix, std::size_t batch) {
  constexpr auto limit = std::numeric_limits<int>::max();
  const auto rows = matrix.size(-2);
  const auto columns = matrix.size(-1);
  const auto row_stride = matrix.stride(-2);
  const auto column_stride = matrix.stride(-1);
  if (!rows || !columns || !batch || rows > limit || columns > limit ||
      batch > limit || row_stride <= 0 || column_stride <= 0 ||
      row_stride > limit || column_stride > limit)
    return false;
  // The BLAS submissions select row-major when the last axis has unit stride.
  if (column_stride == 1 ? std::size_t(row_stride) < columns
                         : row_stride != 1 || std::size_t(column_stride) < rows)
    return false;
  if (batch == 1)
    return true;
  if (matrix.ndim() != 3 || matrix.size(0) != batch ||
      matrix.stride(0) <= 0)
    return false;
  std::size_t span = 1;
  return rules::unary_detail::extend_span(span, rows - 1, row_stride) &&
         rules::unary_detail::extend_span(span, columns - 1, column_stride) &&
         std::size_t(matrix.stride(0)) >= span;
}

inline Support qualify_gemm_storage(const contracts::Gemm::Args &args) {
  const auto dtype = args.y.dtype();
  if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
       dtype != DataType::kFloat32) ||
      args.a.dtype() != dtype || args.b.dtype() != dtype)
    return Support::No("GEMM requires matching FP16, BF16 or FP32 storage");
  const auto batch = args.y.ndim() == 3 ? args.y.size(0) : 1;
  if (!fits_gemm_layout(args.a, batch) || !fits_gemm_layout(args.b, batch) ||
      !fits_gemm_layout(args.y, batch))
    return Support::No("GEMM requires BLAS-compatible matrix and batch strides");
  return Support::Yes();
}

} // namespace infini::ops::cuda_style
