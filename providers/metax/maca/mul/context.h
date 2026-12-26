#pragma once

#include <infini/ops/contracts/mul.h>

#include "../common/primary_handle.h"
#include "../training_backend.h"

namespace infini::ops::metax {

// A new stream on the preparing context is valid after ordering prior work.
// A stream on another current context on the same device is not. This also
// protects the device metadata owned by the high-rank fallback.
class BoundMul : public sdk::Implementation<contracts::Mul> {
  const ContextIdentity owner_ = current_context();

public:
  static bool current(const Context &ctx) {
    return ctx.device.type() == Device::Type::kMetax && metax_training::Backend::current(ctx) &&
           (ctx.stream || current_context().context);
  }

  Support binding_support(const Context &) const final {
    if (!owner_.context || !(owner_ == current_context()))
      return Support::No("MetaX Mul requires its preparing context");
    return Support::Yes();
  }
};

// Apply the same checks when the registry tries a domain implementation
// after a default miss, or selects the optional tuning candidate.
template <class Base> struct CheckedMul final : BoundMul {
  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    if (!current(ctx)) return Support::No("MetaX Mul requires its owning device and stream");
    return Base::supports(ctx, args, attrs);
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    metax_training::Backend::check_launch();
    Base{}.execute(ctx, args, attrs);
  }
};

} // namespace infini::ops::metax
