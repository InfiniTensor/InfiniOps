#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
#include <cmath>
#include <optional>

namespace infini::ops::rules {
// A named, versioned packed-weight format. Int32 alone is not a portable
// quantized-weight descriptor. Provider-specific launch limits stay private.
namespace w4_marlin_detail {
inline bool floating(DataType type) {
  return type == DataType::kFloat16 || type == DataType::kBFloat16;
}
inline bool dimensions(std::size_t k, std::size_t n) {
  return k && n && k % 16 == 0 && n % 64 == 0 &&
      k <= std::size_t(std::numeric_limits<int64_t>::max()) &&
      n <= std::size_t(std::numeric_limits<int64_t>::max()) / 2;
}
inline bool grouping(std::size_t k, int64_t group) {
  return group == -1 || (group > 0 && k % std::size_t(group) == 0);
}
inline bool shape(const Tensor &t, Tensor::Shape dimensions, DataType type) {
  return t.dtype() == type && t.shape() == dimensions;
}
inline const Tensor *pointer(const std::optional<Tensor> &t) { return t ? &*t : nullptr; }
inline Support storage(std::initializer_list<const Tensor *> reads,
                       std::initializer_list<const Tensor *> writes, bool required) {
  for (const auto *t : reads) {
    if (!t) continue;
    auto support = stateful_detail::view(*t, false, required);
    if (!support) return support;
  }
  for (auto write = writes.begin(); write != writes.end(); ++write) {
    if (!*write) continue;
    auto support = stateful_detail::view(**write, true, required);
    if (!support) return support;
    for (const auto *read : reads) {
      if (!read) continue;
      support = stateful_detail::relationship(*read, **write, required);
      if (!support) return support;
    }
    for (auto other = writes.begin(); other != write; ++other) {
      if (!*other) continue;
      support = stateful_detail::relationship(**other, **write, required);
      if (!support) return support;
    }
  }
  return Support::Yes();
}
inline bool vector(const std::optional<Tensor> &t, std::size_t count, DataType type) {
  return !t || shape(*t, {count}, type);
}
} // namespace w4_marlin_detail

template <unsigned Version, class Args, class Attrs>
Support w4_marlin_parameters(const Context &, const Args &a, const Attrs &at, bool storage, bool) {
  static_assert(Version == 1, "unsupported Marlin parameter format");
  using namespace w4_marlin_detail;
  if (a.scales.ndim() != 2 || !floating(a.scales.dtype()) || !a.scales.size(0) || at.size_k <= 0 ||
      !dimensions(std::size_t(at.size_k), a.scales.size(1)) || !grouping(at.size_k, at.group_size) ||
      (at.scheme != 0 && at.scheme != 1) || a.scales_out.shape() != a.scales.shape() ||
      a.scales_out.dtype() != a.scales.dtype())
    return Support::No("invalid Marlin scale shape, format or grouping");
  const auto g = a.scales.size(0), n = a.scales.size(1);
  if (bool(a.qzeros) != (at.scheme == 0) || bool(a.zeros_out) != (at.scheme == 0) ||
      (at.scheme == 0 && (g != (at.group_size == -1 ? 1 : std::size_t(at.size_k / at.group_size)) ||
       !shape(*a.qzeros, {g, n / 8}, DataType::kInt32) ||
       !shape(*a.zeros_out, {g, n / 8}, DataType::kInt32))))
    return Support::No("AWQ requires paired zero buffers; symmetric GPTQ uses no zero buffers");
  return w4_marlin_detail::storage({&a.scales, pointer(a.qzeros)},
      {&a.scales_out, pointer(a.zeros_out)}, storage);
}

template <unsigned Version, class Args, class Attrs>
Support w4_marlin_repack(const Context &, const Args &a, const Attrs &at, bool storage, bool) {
  static_assert(Version == 1, "unsupported Marlin repack format");
  using namespace w4_marlin_detail;
  if (a.out.ndim() != 2 || a.out.size(0) > std::size_t(std::numeric_limits<int64_t>::max()) / 16 ||
      a.out.size(1) % 2 || (at.scheme != 0 && at.scheme != 1))
    return Support::No("invalid Marlin packed destination or checkpoint scheme");
  const auto k = a.out.size(0) * 16, n = a.out.size(1) / 2;
  if (!dimensions(k, n) || a.out.dtype() != DataType::kInt32 ||
      !shape(a.qweight, at.scheme == 0 ? Tensor::Shape{k, n / 8} : Tensor::Shape{k / 8, n}, DataType::kInt32) ||
      !vector(a.perm, k, DataType::kInt32) || (a.perm && at.scheme != 1))
    return Support::No("checkpoint packing, permutation or destination shape differs from Marlin V1");
  return w4_marlin_detail::storage({&a.qweight, pointer(a.perm)}, {&a.out}, storage);
}

template <unsigned Version, class Args, class Attrs>
Support w4_marlin_gemm(const Context &, const Args &a, const Attrs &at, bool storage, bool) {
  static_assert(Version == 1, "unsupported Marlin GEMM format");
  using namespace w4_marlin_detail;
  if (a.a.ndim() != 2 || a.out.ndim() != 2 || a.scales.ndim() != 2 ||
      !a.a.size(0) || !a.scales.size(0) || !floating(a.a.dtype()) ||
      (at.scheme != 0 && at.scheme != 1) || !std::isfinite(at.alpha))
    return Support::No("Marlin GEMM requires nonempty A16 matrices, scales and a finite alpha");
  const auto m = a.a.size(0), k = a.a.size(1), n = a.out.size(1), g = a.scales.size(0);
  if (!dimensions(k, n) || !grouping(k, at.group_size) ||
      !shape(a.out, {m, n}, a.a.dtype()) || !shape(a.packed_weight, {k / 16, n * 2}, DataType::kInt32) ||
      !shape(a.scales, {g, n}, a.a.dtype()) || !vector(a.bias, n, a.a.dtype()) ||
      !vector(a.g_idx, k, DataType::kInt32) || !vector(a.perm, k, DataType::kInt32) ||
      bool(a.g_idx) != bool(a.perm) || (a.perm && at.scheme != 1) ||
      bool(a.zeros) != (at.scheme == 0) ||
      (a.zeros && !shape(*a.zeros, {g, n / 8}, DataType::kInt32)))
    return Support::No("Marlin GEMM packed shapes, dtypes or optional operand pairing differ");
  if ((!at.is_k_full && !a.perm) || (a.perm && at.group_size == -1) ||
      (at.is_k_full && g != (at.group_size == -1 ? 1 : k / std::size_t(at.group_size))) ||
      (a.perm && at.is_k_full && g <= 1) || (!at.is_k_full && std::size_t(at.group_size) >= k))
    return Support::No("invalid full/partial-K activation-order grouping");
  return w4_marlin_detail::storage({&a.a, &a.packed_weight, &a.scales, pointer(a.zeros),
      pointer(a.g_idx), pointer(a.perm), pointer(a.bias)}, {&a.out}, storage);
}
} // namespace infini::ops::rules
