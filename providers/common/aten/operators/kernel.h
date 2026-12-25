#pragma once
#include <infini/ops/source_provider.h>
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <c10/core/impl/LocalDispatchKeySet.h>

namespace infini::ops::aten_ops {
// The build selects one backend and links the matching ATen runtime.
Device::Type backend();
at::Tensor view(const Tensor &t);
Support check_context(const Context &ctx);
template<class C> using Kernel = sdk::Implementation<C>;

template<class Impl>
void bind(sdk::Registry &registry) {
  using C = typename Impl::Contract;
  struct Execution final : sdk::Implementation<C> {
    void execute(const Context &ctx, const typename C::Args &a,
                 const typename C::Attrs &v) override {
      if (auto status = check_context(ctx); !status)
        throw std::runtime_error(status.reason);
      at::NoGradGuard guard;
      // Respect the contract even when the caller enables mixed precision.
      c10::impl::ExcludeDispatchKeyGuard no_autocast(c10::autocast_dispatch_keyset);
      Impl::run(a, v);
    }
  };
  auto p = sdk::source::make_provider<Execution>(std::string("aten.") + C::key);
  p.device = backend();
  p.supports = [](const Context &ctx, const typename C::Args &a, const typename C::Attrs &v) {
    if (auto status = check_context(ctx); !status) return status;
    return Impl::accepts(a, v);
  };
  registry.add<C>(std::move(p));
}
} // namespace infini::ops::aten_ops
