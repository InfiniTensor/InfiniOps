#pragma once

#include <infini/ops/export.h>
#include <infini/rt.h>

#include <memory>

namespace infini::ops {

// Keep this owner alive until the captured graph and its executables have
// been destroyed. EndCapture ends allocation redirection on the capture thread.
class GraphCaptureMemory {
public:
  virtual ~GraphCaptureMemory() = default;
  virtual void EndCapture() = 0;
};

INFINIOPS_API std::shared_ptr<GraphCaptureMemory> BeginGraphCaptureMemory(
    const infini::rt::Device &device, void *stream);

} // namespace infini::ops
