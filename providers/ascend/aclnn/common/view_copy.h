#pragma once
#include "launch.h"

namespace infini::ops::ascend::aclnn {
inline void copy_bytes(const Context &c, void *dest, const void *src, std::size_t bytes) {
  check(aclrtMemcpyAsync(dest, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE,
                         static_cast<aclrtStream>(c.stream)), "Ascend view copy");
}

inline std::size_t view_offset(const Tensor &v, std::size_t i) {
  std::size_t offset = 0;
  for (auto j = v.ndim(); j-- > 0;) {
    offset += i % v.size(j) * v.stride(j);
    i /= v.size(j);
  }
  return offset;
}

inline char *at_offset(const Tensor &v, std::size_t offset) {
  return static_cast<char *>(const_cast<void *>(v.data())) + offset * v.element_size();
}

inline void transfer_view(const Context &c, const Tensor &v, void *dense, bool scatter) {
  if (!v.numel()) return;
  auto *base = at_offset(v, 0);
  if (v.IsContiguous()) {
    copy_bytes(c, scatter ? base : dense, scatter ? dense : base, v.numel() * v.element_size());
    return;
  }
  for (std::size_t i = 0; i < v.numel(); ++i) {
    auto *p = at_offset(v, view_offset(v, i));
    auto *q = static_cast<char *>(dense) + i * v.element_size();
    copy_bytes(c, scatter ? p : q, scatter ? q : p, v.element_size());
  }
}
} // namespace infini::ops::ascend::aclnn
