#ifndef INFINI_OPS_GRAPH_CAPTURE_HANDLE_H_
#define INFINI_OPS_GRAPH_CAPTURE_HANDLE_H_

#include <cstdint>
#include <functional>
#include <vector>

#include "handle.h"

namespace infini::ops {

// Supplies graph-replay metadata and a segment-local update queue to native
// operators. Backends that need to refresh captured host-side inputs before a
// replay can downcast to this common handle type.
class GraphCaptureHandle final : public Handle {
 public:
  using Updates = std::vector<std::function<void()>>;

  GraphCaptureHandle(const void* sequence_lengths_input,
                     const std::vector<int64_t>& sequence_lengths,
                     Updates& updates)
      : sequence_lengths_input(sequence_lengths_input),
        sequence_lengths(sequence_lengths),
        updates(updates) {}

  std::unique_ptr<Handle> Clone() const override {
    return std::make_unique<GraphCaptureHandle>(*this);
  }

  const void* const sequence_lengths_input;
  const std::vector<int64_t>& sequence_lengths;
  Updates& updates;
};

}  // namespace infini::ops

#endif
