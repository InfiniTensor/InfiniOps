#pragma once

#include <infini/ops/source_provider.h>
#include "transfer.h"
#include <type_traits>

namespace infini::ops::movement {
namespace rt = infini::rt::runtime;

// Adapt small non-dense unary views without changing their public descriptors.
// A lease must remain alive on the submitting stream, including on exceptions.
template<class C, class Dense> class StridedUnary final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  std::unique_ptr<Dense> inner_;

  static Tensor dense(const Tensor &t, void *ptr) {
    return Tensor(ptr, t.shape(), t.dtype(), t.device());
  }
  transfer::Runs gather_, scatter_;

  static void enqueue(const transfer::Runs &runs, const Tensor &src, const Tensor &dst,
                      rt::Stream stream) {
    runs.each(dst, src, dst, 0, [&](char *to, const char *from, std::size_t bytes) {
      transfer::submit(stream, to, from, bytes);
    });
  }

public:
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!ctx.acquire_workspace || !transfer::supports(ctx) || a.input.dtype() != DataType::kFloat32 ||
        a.out.dtype() != DataType::kFloat32 || a.input.numel() > 1024 || a.out.numel() > 1024 ||
        a.input.ndim() < 1 || a.input.ndim() > 8 ||
        (a.out.numel() && a.input.IsContiguous() && a.out.IsContiguous()))
      return Support::No("requires small FP32 views and stream-ordered device scratch");
    return Support::Yes();
  }
  StridedUnary(const Context &ctx, const Args &a, const Attrs &attrs) {
    if (!a.out.numel()) return;
    Args descriptor{dense(a.input, nullptr), dense(a.out, nullptr)};
    gather_ = transfer::Runs::describe(descriptor.input, a.input, descriptor.input);
    scatter_ = transfer::Runs::describe(a.out, descriptor.out, a.out);
    if constexpr (std::is_constructible_v<Dense, const Context &, const Args &>)
      inner_ = std::make_unique<Dense>(ctx, descriptor);
    else if constexpr (std::is_constructible_v<Dense, const Args &, const Attrs &>)
      inner_ = std::make_unique<Dense>(descriptor, attrs);
    else if constexpr (std::is_constructible_v<Dense, const Args &>)
      inner_ = std::make_unique<Dense>(descriptor);
    else
      inner_ = std::make_unique<Dense>();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    if (!a.out.numel()) return;
    const auto size = (a.input.numel() * sizeof(float) + 255) & ~std::size_t(255);
    const auto total = size + a.out.numel() * sizeof(float);
    auto lease = ctx.acquire_workspace(total);
    if (!lease.data || lease.size_in_bytes < total)
      throw std::runtime_error("insufficient device scratch");
    auto *x = static_cast<char *>(lease.data.get()), *y = x + size;
    const auto stream = static_cast<rt::Stream>(ctx.stream);
    const Args temporary{dense(a.input, x), dense(a.out, y)};
    enqueue(gather_, a.input, temporary.input, stream);
    inner_->execute(ctx, temporary, attrs);
    enqueue(scatter_, temporary.out, a.out, stream);
  }
};

template<class C, class Dense>
void register_strided(sdk::Registry &registry, Device::Type device, std::string prefix) {
  auto p = sdk::source::make_provider<StridedUnary<C, Dense>>(prefix + C::key);
  p.device = device;
  registry.add_domain<C>(std::move(p));
}
} // namespace infini::ops::movement
