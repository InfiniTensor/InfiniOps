#ifndef INFINI_OPS_COMMON_OP_UTILS_PAD_H_
#define INFINI_OPS_COMMON_OP_UTILS_PAD_H_

#include <cstddef>
#include <limits>

#include "base/pad.h"

namespace infini::ops::constant_pad {

// Both dense providers write the border before copying the input. Reject
// overlapping buffers before either write, including partially aliased views.
inline bool Supports(Device::Type device, const Tensor input,
                     const std::vector<int64_t>& pad, const std::string& mode,
                     const Tensor out) {
  const auto rank = input.ndim();
  if (mode != "constant" || input.device().type() != device ||
      input.device() != out.device() || input.dtype() != out.dtype() ||
      (input.dtype() != DataType::kFloat16 &&
       input.dtype() != DataType::kBFloat16 &&
       input.dtype() != DataType::kFloat32) ||
      pad.empty() || pad.size() % 2 || pad.size() / 2 > rank ||
      rank != out.ndim() || rank > 8 || input.strides().size() != rank ||
      out.strides().size() != rank)
    return false;

  const auto limit = std::numeric_limits<std::ptrdiff_t>::max() /
                     input.element_size();
  std::size_t count = 1;
  for (std::size_t i = 0; i < rank; ++i) {
    const auto axis = rank - 1 - i;
    const auto left = i < pad.size() / 2 ? pad[2 * i] : 0;
    const auto right = i < pad.size() / 2 ? pad[2 * i + 1] : 0;
    const auto extent = out.size(axis);
    if (left < 0 || right < 0 || extent > limit / count ||
        input.size(axis) > extent ||
        extent - input.size(axis) !=
            static_cast<uint64_t>(left) + static_cast<uint64_t>(right))
      return false;
    if (extent) count *= extent;
  }
  if (!input.IsContiguous() || !out.IsContiguous()) return false;
  if ((input.numel() && !input.data()) || (out.numel() && !out.data()))
    return false;
  if (!input.numel() || !out.numel()) return true;
  const auto src = reinterpret_cast<std::uintptr_t>(input.data());
  const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
  return src < dst ? dst - src >= input.numel() * input.element_size()
                   : src - dst >= out.numel() * out.element_size();
}

// Pairs are ordered from the last axis. Rebind the pointer on every call
// because a cached operator may be replayed with different storage.
inline Tensor Interior(const Tensor input, const std::vector<int64_t>& pad,
                       Tensor out) {
  std::size_t offset = 0;
  for (std::size_t i = 0; i < pad.size() / 2; ++i)
    offset += pad[2 * i] * out.stride(out.ndim() - 1 - i);
  auto* data = static_cast<std::byte*>(out.data());
  return Tensor{data + offset * out.element_size(), input.shape(), out.dtype(),
                out.device(), out.strides()};
}

}  // namespace infini::ops::constant_pad

#endif  // INFINI_OPS_COMMON_OP_UTILS_PAD_H_
