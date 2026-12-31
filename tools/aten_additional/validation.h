#pragma once
#include <mutation/dense.h>

namespace infini::ops::rules::mutation {
// The left operand is a storage owner. Broadcasting may expand a reader
// into this extent, but never the other way round.
inline bool compatible(const Tensor &self, const Tensor &other) {
  const auto a = self.shape();
  const auto b = other.shape();
  if (a.size() < b.size() || self.dtype() != other.dtype()) return false;
  for (std::size_t i = 0; i < b.size(); ++i) {
    if (b[i] != 1 && b[i] != a[a.size() - b.size() + i]) return false;
  }
  return true;
}
} // namespace infini::ops::rules::mutation
