#pragma once
#include <infini/ops/runtime.h>
#include <infini/rt/memory_manager.h>
#include <stdexcept>

namespace infini::ops {
// Bind once per execution stream. The framework owns stream and graph lifetimes.
inline Context make_context(rt::MemoryClient client) {
  Context ctx(client.device());
  ctx.stream = client.allocation_stream();
  ctx.acquire_workspace = [client = std::move(client)](std::size_t bytes) mutable {
    if (!bytes) return WorkspaceLease{};
    auto storage = client.allocate(bytes);
    return WorkspaceLease{
        std::shared_ptr<void>(storage.retain(), storage.mutable_data()), bytes};
  };
  return ctx;
}

// Use at a stream handoff. Views borrow the tensor and must not outlive it.
inline Tensor read(const Context &ctx, const rt::Tensor &tensor) {
  if (tensor.device() != ctx.device)
    throw std::invalid_argument("input and execution devices differ");
  tensor.data(static_cast<rt::runtime::Stream>(ctx.stream));
  return tensor.view();
}
inline Tensor read(const Context &, const rt::Tensor &&) = delete;
inline Tensor write(const Context &ctx, rt::Tensor &tensor) {
  if (tensor.device() != ctx.device)
    throw std::invalid_argument("output and execution devices differ");
  tensor.mutable_data(static_cast<rt::runtime::Stream>(ctx.stream));
  return tensor.view();
}
} // namespace infini::ops
