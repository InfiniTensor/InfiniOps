#pragma once

#include <stdexcept>

namespace infini::ops::ascend::aclnn {
// Cache and view types are supplied by the selected backend, not an implicit
// include order or a particular frozen helper namespace.
template <bool Checked, class Cache, class View>
auto bind_descriptor(Cache &cache, const View &tensor) {
  auto *descriptor = cache.get(const_cast<void *>(tensor.data()));
  if constexpr (Checked) {
    if (!descriptor)
      throw std::runtime_error("Ascend ACLNN could not bind a tensor descriptor");
  }
  return descriptor;
}
} // namespace infini::ops::ascend::aclnn
