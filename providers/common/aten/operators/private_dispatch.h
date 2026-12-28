#pragma once
#include <ATen/core/dispatch/Dispatcher.h>

namespace infini::ops::aten_ops {
// A backend-wide fallback may run a missing PrivateUse1 kernel on CPU.
// Admit composites only for individually qualified operator/SDK pairs.
inline bool has_device_out(const char *name, bool verified_composite, const char *overload = "out") {
  using Key = c10::DispatchKey;
  const auto op = c10::Dispatcher::singleton().findSchema({name, overload});
  if (!op) return false;
  if (op->hasKernelForDispatchKey(Key::PrivateUse1)) return true;
  return verified_composite &&
         (op->hasKernelForDispatchKey(Key::CompositeExplicitAutograd) ||
          op->hasKernelForDispatchKey(Key::CompositeImplicitAutograd));
}
} // namespace infini::ops::aten_ops
