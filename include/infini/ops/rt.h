#pragma once
#include <infini/ops/runtime.h>
#include <infini/rt/memory_manager.h>
#include <stdexcept>

namespace infini::ops {
// Keep the concrete RT dependency in this opt-in adapter. Context copies
// share one allocator and each request crosses only one callback boundary.
inline WorkspaceLease
detail::StreamWorkspace::operator()(std::size_t bytes) const {
  if (!bytes)
    return {};
  auto storage = allocator->allocate(device, bytes);
  return {std::shared_ptr<void>(storage.retain(), storage.mutable_data()),
          bytes};
}

// Bind once per execution stream. The framework owns stream and graph
// lifetimes.
inline Context make_context(rt::MemoryClient client) {
  Context ctx(client.device());
  ctx.stream = client.allocation_stream();
  ctx.acquire_workspace = detail::StreamWorkspace{
      ctx.device, ctx.stream,
      std::make_shared<rt::MemoryClient>(std::move(client))};
  return ctx;
}

// Use at a stream handoff. Views borrow the tensor and must not outlive it.
inline Tensor read(const Context &ctx, const rt::Tensor &tensor) {
  ctx.validate_binding();
  if (tensor.device() != ctx.device)
    throw std::invalid_argument("input and execution devices differ");
  tensor.data(static_cast<rt::runtime::Stream>(ctx.stream));
  return tensor.view();
}
inline Tensor read(const Context &, const rt::Tensor &&) = delete;
inline Tensor write(const Context &ctx, rt::Tensor &tensor) {
  ctx.validate_binding();
  if (tensor.device() != ctx.device)
    throw std::invalid_argument("output and execution devices differ");
  tensor.mutable_data(static_cast<rt::runtime::Stream>(ctx.stream));
  return tensor.view();
}
} // namespace infini::ops
