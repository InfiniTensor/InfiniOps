#pragma once
#include <marlin_pack/dense.h>
#include <cstdint>

namespace infini::ops::rules::marlin_pack {
inline bool shape(const Tensor &t, DataType dt, std::initializer_list<int64_t> dims) {
  if (t.dtype() != dt || t.ndim() != dims.size()) return false;
  size_t i = 0;
  for (auto d : dims)
    if (d <= 0 || t.size(i++) != d) return false;
  return true;
}

template<unsigned Version, class A, class V>
Support validate(const Context &, const A &a, const V &v, bool execution, bool) {
  const auto fp = a.scales.dtype();
  const auto i32 = DataType::kInt32;
  const bool i8 = a.input.dtype() == DataType::kInt8;
  if ((fp != DataType::kFloat16 && fp != DataType::kBFloat16) ||
      (!i8 && fp != a.input.dtype()) || a.input.ndim() != 2 || a.scales.ndim() != 3 ||
      a.order.ndim() != 1 || v.routes <= 0 || v.block_rows <= 0 ||
      v.block_rows > INT32_MAX || (v.bits != 4 && v.bits != 8))
    return Support::No("invalid Marlin domain or attributes");
  const int64_t m = a.input.size(0), k = a.input.size(1), capacity = a.order.size(0);
  const int64_t e = a.scales.size(0), g = a.scales.size(1), n = a.scales.size(2);
  const int64_t pack = 32 / v.bits;
  if (m <= 0 || m > INT32_MAX / v.routes || k <= 0 || k > INT32_MAX ||
      k % (i8 ? 32 : 16) || g <= 0 || k % g || (i8 && g != 1) ||
      n <= 0 || n > INT32_MAX || n % 64 || e <= 0 || e > INT32_MAX ||
      capacity <= 0 || capacity > INT32_MAX)
    return Support::No("inconsistent Marlin tile or group dimensions");
  const int64_t rows = m * v.routes;
  const int64_t blocks = (capacity + v.block_rows - 1) / v.block_rows;
  if (blocks * v.block_rows > INT32_MAX ||
      !shape(a.packed, i32, {e, k / 16, n * (16 / pack)}) ||
      !shape(a.out, fp, {rows, n}) || !shape(a.order, i32, {capacity}) ||
      !shape(a.groups, i32, {blocks}) || !shape(a.count, i32, {1}) ||
      (a.bias && !shape(*a.bias, fp, {e, n})) ||
      (a.zeros && !shape(*a.zeros, i32, {e, g, n / pack})) ||
      bool(a.input_scales) != i8 ||
      (i8 && !shape(*a.input_scales, DataType::kFloat32, {m, 1})))
    return Support::No("incorrect packing, source, route table or result metadata");
  if (bool(a.perm) != bool(a.group_index) ||
      (a.perm && (i8 || !shape(*a.perm, i32, {e,k}) || !shape(*a.group_index, i32, {e,k}))))
    return Support::No("permutation and scale group indices must be paired");
  if (a.weights) {
    auto dt = a.weights->dtype();
    if ((dt != fp && dt != DataType::kFloat32) ||
        (!shape(*a.weights, dt, {m, v.routes}) && !shape(*a.weights, dt, {rows})))
      return Support::No("expected flat or rank-two route weights");
  }
  dense::Footprints f;
  f.read(a.input); f.read(a.packed); f.read(a.scales); f.read(a.bias);
  f.read(a.input_scales); f.read(a.zeros); f.read(a.group_index); f.read(a.perm);
  f.read(a.order); f.read(a.groups); f.read(a.count); f.read(a.weights);
  f.write(a.out);
  return f.check(execution);
}
} // namespace infini::ops::rules::marlin_pack
