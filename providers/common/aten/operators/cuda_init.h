#pragma once
#include <ATen/Context.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <stdexcept>

namespace infini::ops::aten_ops {
bool cuda_stream_detached();

// Borrowed views bypass Torch's native tensor factory and allocator startup.
// Only a selected nonempty dispatch may reach this point. Execution has
// checked the active device and installed any caller-supplied stream.
inline void initialize_cuda_dispatch() {
  // Avoid a stream query on every invocation. A failed first call retries.
  static const bool ready = [] {
    if (!cuda_stream_detached())
      throw std::runtime_error("ATen CUDA initialization requires execution outside graph capture");
    c10::impl::VirtualGuardImpl cuda(c10::DeviceType::CUDA);
    c10::StreamGuard restore(cuda.getStream(cuda.getDevice()));
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    return true;
  }();
  (void)ready;
}
} // namespace infini::ops::aten_ops
