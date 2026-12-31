#include "aten_call_scope.h"

namespace infini::ops {
namespace {
thread_local detail::AtenCallScope *active = nullptr;
}

detail::AtenCallScope::AtenCallScope(AtenCall call) noexcept
    : call_(call), previous_(active) {
  active = this;
}

detail::AtenCallScope::~AtenCallScope() { active = previous_; }

const AtenCall *current_aten_call() noexcept {
  return active ? &active->call_ : nullptr;
}

bool claim_aten_call(const AtenCall *call) noexcept {
  if (!active || call != &active->call_ || active->claimed_) return false;
  active->claimed_ = true;
  return true;
}
} // namespace infini::ops
