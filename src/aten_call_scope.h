#pragma once
#include <infini/ops/aten_audit.h>

namespace infini::ops::detail {
// Only SDK implementation code can publish a call. Keep both the scope
// constructor and the TLS slot private to the shared library.
class INFINIOPS_INTERNAL AtenCallScope final {
 public:
  explicit AtenCallScope(AtenCall call) noexcept;
  ~AtenCallScope();
  AtenCallScope(const AtenCallScope &) = delete;
  AtenCallScope &operator=(const AtenCallScope &) = delete;

 private:
  friend const AtenCall *infini::ops::current_aten_call() noexcept;
  friend bool infini::ops::claim_aten_call(const AtenCall *) noexcept;
  const AtenCall call_;
  AtenCallScope *const previous_;
  bool claimed_ = false;
};
} // namespace infini::ops::detail
