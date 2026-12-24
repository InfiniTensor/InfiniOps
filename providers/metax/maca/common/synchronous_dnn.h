#pragma once

#include "primary_handle.h"
#include <infini/ops/runtime.h>
#include <mcdnn/mcdnn.h>

namespace infini::ops::metax {

// Sum and SoftmaxBackward finish their stream work before returning. Their
// plans own descriptors, but never retain a worker's handle across calls.
class SynchronousDnn {
  struct Library {
    using Handle = mcdnnHandle_t;
    static constexpr const char *name = "synchronous mcDNN";
    static constexpr auto success = MCDNN_STATUS_SUCCESS;
    static constexpr auto create = mcdnnCreate;
    static constexpr auto destroy = mcdnnDestroy;
  };
  const ContextIdentity owner_ = current_context();

 public:
  Support binding_support() const {
    if (!owner_.context || !(current_context() == owner_))
      return Support::No("mcDNN requires its preparing context");
    return Support::Yes();
  }

  template <class Function>
  void with_handle(const Context &ctx, Function operation) const {
    int ordinal = -1;
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    mcCtx_t stream_owner{};
    if (!binding_support() || mcGetDevice(&ordinal) != mcSuccess || ordinal != ctx.device.index() ||
        (stream && (mcStreamGetCtx(stream, &stream_owner) != mcSuccess ||
                    stream_owner != owner_.context)))
      throw std::invalid_argument("mcDNN requires its preparing context and an owned stream");

    // Each worker owns one retained handle per primary device. An explicit
    // non-primary context has no safe retention API; keep its handle local.
    const bool shared = is_active_primary<Library>(ordinal, owner_);
    mcdnnHandle_t handle{};
    try {
      if (shared) {
        handle = primary_handle<Library>(ordinal, owner_);
      } else if (mcdnnCreate(&handle) != MCDNN_STATUS_SUCCESS || !handle) {
        throw std::runtime_error("could not create private mcDNN handle");
      }
      const auto status = mcdnnSetStream(handle, stream);
      if (status != MCDNN_STATUS_SUCCESS)
        throw std::runtime_error(mcdnnGetErrorString(status));
      operation(handle);
    } catch (...) {
      // Failed binding, dispatch or synchronization must not poison the next call.
      if (shared) worker_handles<Library>().erase(ordinal);
      else if (handle) mcdnnDestroy(handle);
      throw;
    }
    if (!shared && mcdnnDestroy(handle) != MCDNN_STATUS_SUCCESS)
      throw std::runtime_error("could not release private mcDNN handle");
  }
};

} // namespace infini::ops::metax
