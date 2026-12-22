#pragma once
#include <infini/ops/compat/contract.h>
#include <infini/ops/provider_sdk.h>

namespace infini::ops::compat {
// The compatibility object owns the original binding and ABI. It only
// translates lifetime and holds the same typed plan as a modern caller.
template <class Contract> class ProjectedPlan {
  mutable std::optional<sdk::Plan<Contract>> plan_;
  bool disabled_ = false;

public:
  void bind(const Context &ctx, const typename Contract::Args &args,
            const typename Contract::Attrs &attrs, Preparation purpose, bool capture) {
    if (purpose == Preparation::Other) return;
    const auto use = purpose == Preparation::CachedCall ? sdk::Use::Cached : sdk::Use::Retained;
    plan_ = sdk::global_registry().try_automatic<Contract>(ctx, args, attrs, use, capture);
  }
  void disable() noexcept { disabled_ = true; }
  explicit operator bool() const { return plan_.has_value() && !disabled_; }
  bool run(const Context &ctx, const typename Contract::Args &args,
           const typename Contract::Attrs &attrs) const {
    return *this && plan_->run_if_supported(ctx, args, attrs);
  }
};
} // namespace infini::ops::compat
