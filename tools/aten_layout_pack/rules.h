#pragma once

#include <infini/ops/layout/matrix.h>
#include <aten_layout/dense.h>

namespace infini::ops::rules::matrix {
inline bool indices(const Tensor &x, unsigned rank) {
  return x.dtype() == DataType::kInt64 && x.ndim() == rank;
}

inline bool values(const Tensor &x, unsigned rank, DataType t) {
  return x.ndim() == rank && x.dtype() == t &&
         (t == DataType::kFloat32 || t == DataType::kFloat64);
}

inline bool coo(const Tensor &index, const Tensor &value, std::uint64_t rows,
                std::uint64_t columns, DataType t) {
  return indices(index, 2) && values(value, 1, t) &&
         layout::SparseMatrix{rows, columns, value.size(0)}.coo(index.size(0), index.size(1));
}

inline bool csr(const Tensor &offsets, const Tensor &columns, const Tensor &value,
                std::uint64_t m, std::uint64_t n, DataType t) {
  return indices(offsets, 1) && indices(columns, 1) && values(value, 1, t) &&
         layout::SparseMatrix{m, n, value.size(0)}.csr(offsets.size(0), columns.size(0));
}

template <class A, class V>
bool sparse_hybrid_mm(const A &a, const V &v) {
  auto t = a.right.dtype();
  return v.rows > 0 && values(a.right, 2, t) && coo(a.indices, a.values, v.rows, a.right.size(0), t) &&
         indices(a.out_indices, 2) && a.out_indices.size(0) == 1 &&
         values(a.out_values, 2, t) && a.out_values.size(0) == a.out_indices.size(1) &&
         a.out_values.size(0) <= static_cast<std::uint64_t>(v.rows) &&
         a.out_values.size(0) <= a.values.size(0) && a.out_values.size(1) == a.right.size(1);
}

template <class A, class V>
bool sparse_addmm(const A &a, const V &v) {
  auto t = a.right.dtype();
  return v.rows > 0 && values(a.right, 2, t) &&
         coo(a.base_indices, a.base_values, v.rows, a.right.size(1), t) &&
         coo(a.indices, a.values, v.rows, a.right.size(0), t) &&
         coo(a.out_indices, a.out_values, v.rows, a.right.size(1), t);
}

template <class A, class V>
bool sparse_sampled_addmm(const A &a, const V &) {
  auto t = a.right.dtype();
  return values(a.lhs, 2, t) && values(a.right, 2, t) && a.lhs.size(1) == a.right.size(0) &&
         csr(a.offsets, a.columns, a.values, a.lhs.size(0), a.right.size(1), t) &&
         csr(a.out_offsets, a.out_columns, a.out_values, a.lhs.size(0), a.right.size(1), t) &&
         a.values.size(0) == a.out_values.size(0);
}

inline bool blocked_type(DataType t) {
  return t == DataType::kFloat16 || t == DataType::kBFloat16 || t == DataType::kFloat32;
}

template <class A, class V>
bool pack_matrix_tiles(const A &a, const V &v) {
  auto &b = a.out;
  return a.input.ndim() == 2 && b.ndim() == 4 && blocked_type(a.input.dtype()) &&
         a.input.dtype() == b.dtype() && v.block_rows > 0 && v.block_columns > 0 &&
         static_cast<std::uint64_t>(v.block_rows) == b.size(2) &&
         static_cast<std::uint64_t>(v.block_columns) == b.size(3) &&
         layout::ColumnMajorTiles{b.size(0), b.size(1), b.size(2), b.size(3)}
             .describes(a.input.size(0), a.input.size(1));
}

template <class A, class V>
bool matmul_tiled_rhs(const A &a, const V &) {
  auto &b = a.right;
  auto t = a.lhs.dtype();
  return a.lhs.ndim() == 2 && a.out.ndim() == 2 && b.ndim() == 4 &&
         blocked_type(t) && b.dtype() == t && a.out.dtype() == t &&
         a.lhs.size(0) == a.out.size(0) &&
         layout::ColumnMajorTiles{b.size(0), b.size(1), b.size(2), b.size(3)}
             .describes(a.lhs.size(1), a.out.size(1));
}
} // namespace infini::ops::rules::matrix
