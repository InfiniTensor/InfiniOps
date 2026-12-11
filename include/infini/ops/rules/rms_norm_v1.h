#pragma once
#include <infini/ops/runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infini::ops::rules {
namespace rms_detail {
inline std::size_t multiply(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::invalid_argument("RMSNorm extent overflow");
  return a * b;
}
inline std::size_t add(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::invalid_argument("RMSNorm extent overflow");
  return a + b;
}
inline std::size_t element_bytes(DataType dtype) {
  switch (dtype) {
  case DataType::kFloat16:
  case DataType::kBFloat16:
    return 2;
  case DataType::kFloat32:
    return 4;
  case DataType::kFloat64:
    return 8;
  default:
    throw std::invalid_argument("RMSNorm unsupported dtype");
  }
}
inline std::size_t span(const Tensor &tensor) {
  bool empty = false;
  for (std::size_t i = 0; i < tensor.ndim(); ++i) {
    if (tensor.stride(i) < 0)
      throw std::invalid_argument("RMSNorm requires nonnegative strides");
    empty = empty || tensor.size(i) == 0;
  }
  if (empty)
    return 0;
  std::size_t result = 1;
  for (std::size_t i = 0; i < tensor.ndim(); ++i) {
    result = add(result, multiply(tensor.size(i) - 1,
                                  static_cast<std::size_t>(tensor.stride(i))));
  }
  result = multiply(result, element_bytes(tensor.dtype()));
  if (result >
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))
    throw std::invalid_argument("RMSNorm span exceeds indexing range");
  return result;
}
inline bool injective(const Tensor &tensor) {
  for (auto size : tensor.shape())
    if (!size)
      return true;
  std::array<std::pair<std::size_t, std::size_t>, 3> dimensions{};
  if (tensor.ndim() > dimensions.size())
    return false;
  std::size_t count = 0;
  for (std::size_t i = 0; i < tensor.ndim(); ++i)
    if (tensor.size(i) > 1)
      dimensions[count++] = {static_cast<std::size_t>(tensor.stride(i)),
                             tensor.size(i)};
  std::sort(dimensions.begin(), dimensions.begin() + count);
  std::size_t covered = 1;
  for (std::size_t i = 0; i < count; ++i) {
    const auto &dim = dimensions[i];
    if (dim.first < covered)
      return false;
    covered = add(covered, multiply(dim.second - 1, dim.first));
  }
  return true;
}
inline bool overlaps(const Tensor &a, const Tensor &b) {
  if (!a.data() || !b.data())
    return false;
  const auto ap = reinterpret_cast<std::uintptr_t>(a.data());
  const auto bp = reinterpret_cast<std::uintptr_t>(b.data());
  const auto as = span(a), bs = span(b);
  if (!as || !bs)
    return false;
  if (ap > std::numeric_limits<std::uintptr_t>::max() - as ||
      bp > std::numeric_limits<std::uintptr_t>::max() - bs)
    throw std::invalid_argument("RMSNorm address range overflow");
  return ap < bp + bs && bp < ap + as;
}
} // namespace rms_detail

// Pure metadata validation: no host/device data reads, allocations of device
// resources, native construction, stream changes or implicit fallback.
template <unsigned Version, class Args, class Attrs>
Support rms_norm(const Context &context, const Args &args, const Attrs &attrs,
                 bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported RMSNorm semantic rule version");
  try {
    if (!std::isfinite(attrs.eps) || attrs.eps < 0)
      return Support::No("RMSNorm eps must be finite and nonnegative");
    const auto &input = args.input;
    const auto &weight = args.weight;
    const auto &out = args.out;
    if ((input.ndim() != 2 && input.ndim() != 3) ||
        input.shape() != out.shape() || input.dtype() != out.dtype())
      return Support::No("RMSNorm input/output shape or dtype mismatch");
    if (weight.ndim() != 1 || !input.size(-1) ||
        weight.size(0) != input.size(-1))
      return Support::No("RMSNorm weight must match the last dimension");
    for (const Tensor *tensor : {&input, &weight, &out}) {
      if (tensor->device() != context.device ||
          tensor->shape().size() != tensor->strides().size())
        return Support::No(
            "RMSNorm tensor device or stride cardinality mismatch");
      const auto bytes = rms_detail::span(*tensor);
      if (tensor->stride(-1) != 1)
        return Support::No("RMSNorm last dimension must be contiguous");
      if (require_storage && bytes && !tensor->data())
        return Support::No("RMSNorm nonempty execution storage is null");
      if (tensor->data() && reinterpret_cast<std::uintptr_t>(tensor->data()) %
                                rms_detail::element_bytes(tensor->dtype()))
        return Support::No("RMSNorm storage is unaligned");
    }
    if (!rms_detail::injective(out))
      return Support::No("RMSNorm output strides overlap");
    const bool exact_alias =
        input.data() == out.data() && input.strides() == out.strides();
    if ((rms_detail::overlaps(input, out) &&
         !(permits_exact_input_alias && exact_alias)) ||
        rms_detail::overlaps(weight, out))
      return Support::No(
          "RMSNorm output overlaps an input outside its alias contract");
    return Support::Yes();
  } catch (const std::invalid_argument &error) {
    return Support::No(error.what());
  }
}

} // namespace infini::ops::rules
