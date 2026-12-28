#pragma once

#include <infini/ops/runtime.h>

#include <algorithm>
#include <initializer_list>

namespace infini::ops::rules::functional_metadata {

inline bool broadcast_many(const Tensor &out, std::initializer_list<const Tensor *> inputs) {
  std::size_t rank = 0;
  for (auto *x : inputs)
    if (x) rank = std::max<std::size_t>(rank, x->ndim());
  if (out.ndim() != rank) return false;
  for (std::size_t i = 1; i <= rank; ++i) {
    std::size_t size = 1;
    for (auto *x : inputs) {
      if (!x || i > x->ndim()) continue;
      const auto n = x->size(x->ndim() - i);
      if (n == 1) continue;
      if (size != 1 && n != size) return false;
      size = n;
    }
    if (size != out.size(rank - i)) return false;
  }
  return true;
}

} // namespace infini::ops::rules::functional_metadata
