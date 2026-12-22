#pragma once

#include <infini/ops/runtime.h>
#include <acl/acl.h>
#include <cstring>

namespace infini::ops::ascend::decode {

// Direct submissions retain their normal address rebinding, scratch allocation
// and control checks on every invocation. They do not authorize native capture.
// These predicates further restrict an already validated, prepared Plan.
inline bool qualified() noexcept {
#ifdef INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY
  const auto *soc = aclrtGetSocName();
  return soc && std::strcmp(soc, "Ascend910B2C") == 0;
#else
  return false;
#endif
}

inline bool batch(std::size_t rows) noexcept {
  return rows >= 1 && rows <= 8;
}

inline bool hidden(const Tensor &t) noexcept {
  return t.ndim() == 2 && batch(t.size(0)) && t.size(1) >= 128 &&
         t.size(1) % 128 == 0 && t.IsContiguous();
}

inline bool bf16(const Tensor &t) noexcept {
  return t.dtype() == DataType::kBFloat16;
}
} // namespace infini::ops::ascend::decode
