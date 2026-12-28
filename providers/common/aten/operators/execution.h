#pragma once
#include <infini/ops/source_provider.h>
#include <ATen/core/Tensor.h>
#include <ATen/core/grad_mode.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/LocalDispatchKeySet.h>

namespace infini::ops::aten_ops {
// The build selects one backend and links the matching ATen runtime.
Device::Type backend();
at::Tensor view(const Tensor &t);
Support check_context(const Context &ctx);
void bind_stream(c10::OptionalStreamGuard &guard, void *handle, c10::DeviceIndex index);
#ifdef INFINIOPS_ATEN_NPU_VIEWS
void flush_submissions();
#endif
template<class C> using Kernel = sdk::Implementation<C>;

template<class Impl, bool Extend = false>
void bind(sdk::Registry &registry, bool (*available)() = nullptr) {
  using C = typename Impl::Contract;
  struct Execution final : sdk::Implementation<C> {
    void execute(const Context &ctx, const typename C::Args &a,
                 const typename C::Attrs &v) override {
      if (auto status = check_context(ctx); !status)
        throw std::runtime_error(status.reason);
      c10::OptionalStreamGuard stream;
      if (ctx.stream) bind_stream(stream, ctx.stream, ctx.device.index());
      at::NoGradGuard guard;
      // Respect the contract even when the caller enables mixed precision.
      c10::impl::ExcludeDispatchKeyGuard no_autocast(c10::autocast_dispatch_keyset);
#ifdef INFINIOPS_ATEN_NPU_VIEWS
      if (ctx.stream) {
        try {
          Impl::run(a, v);
        } catch (...) {
          // A failed invocation can already have queued work.
          flush_submissions();
          throw;
        }
        flush_submissions();
        return;
      }
#endif
      Impl::run(a, v);
    }
  };
  auto p = sdk::source::make_provider<Execution>(std::string("aten.") + C::key);
  p.device = backend();
  p.supports = [available](const Context &ctx, const typename C::Args &a, const typename C::Attrs &v) {
    if (auto status = check_context(ctx); !status) return status;
    if constexpr (Extend) {
      if (available && !available())
        return Support::No("ATen operator lacks a qualified device dispatch registration");
    }
    return Impl::accepts(a, v);
  };
  if constexpr (Extend) {
    if (registry.has_implementation<C>(backend()))
      return registry.add_domain(std::move(p));
  }
  registry.add<C>(std::move(p));
}
} // namespace infini::ops::aten_ops
