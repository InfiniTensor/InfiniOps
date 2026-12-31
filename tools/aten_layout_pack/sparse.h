#pragma once
#include <ATen/ops/_validate_sparse_coo_tensor_args.h>
#include <ATen/ops/_validate_sparse_csr_tensor_args.h>
#include <ATen/ops/sparse_coo_tensor.h>
#include <ATen/ops/sparse_csr_tensor.h>

namespace infini::ops::aten_ops::matrix {
// Check data invariants on the execution stream before index-based access.
// The constructor alone does not check bounds under default Torch settings.
inline at::Tensor coo(const Tensor &indices, const Tensor &values,
                      std::int64_t rows, std::int64_t columns) {
  const auto i = view(indices), x = view(values);
  at::_validate_sparse_coo_tensor_args(i, x, {rows, columns});
  return at::sparse_coo_tensor(i, x, {rows, columns}, x.options().layout(at::kSparse));
}

inline at::Tensor csr(const Tensor &offsets, const Tensor &columns, const Tensor &values,
                      std::int64_t m, std::int64_t n) {
  const auto p = view(offsets), j = view(columns), x = view(values);
  at::_validate_sparse_csr_tensor_args(p, j, x, {m, n});
  return at::sparse_csr_tensor(p, j, x, {m, n}, x.options().layout(at::kSparseCsr));
}
} // namespace infini::ops::aten_ops::matrix
