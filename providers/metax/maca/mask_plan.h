#pragma once

#include "training_backend.h"
#include "common/primary_handle.h"

namespace infini::ops::metax_training {
// Use the original Backend instantiation as the generic fallback.
struct MaskBackend : Backend {};

template <class Contract> class MaskPlan : public sdk::Implementation<Contract> {
public:
  MaskPlan() {
    if (!owner_.context)
      throw std::invalid_argument("MetaX mask plan requires an active context");
  }

  Support binding_support(const Context &ctx) const final {
    if (!ctx.stream || !(metax::current_context() == owner_) || !Backend::current(ctx))
      return Support::No("MetaX mask plan requires a stream in its preparing context");
    return Support::Yes();
  }

private:
  const metax::ContextIdentity owner_ = metax::current_context();
};
} // namespace infini::ops::metax_training
