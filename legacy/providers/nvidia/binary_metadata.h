#pragma once

#include "../../../providers/nvidia/cuda/plan_metadata.h"

#include <optional>

namespace infini::ops::nvidia {

// Legacy single-launch binary kernels report asynchronous errors through
// the caller's stream, as before. Linear layouts retain no native resources.
// Only an uploaded descriptor pins a submission to its allocating context.
class LegacyBinaryMetadata {
public:
  std::byte *Allocate(std::size_t bytes) { return buffer_.emplace().Allocate(bytes); }
  void publish() const { buffer_->publish(); }
  void validate(cudaStream_t stream) const {
    if (buffer_) buffer_->validate(stream);
  }
  static void check_launch() noexcept {}

private:
  std::optional<PlanMetadata> buffer_;
};

} // namespace infini::ops::nvidia
