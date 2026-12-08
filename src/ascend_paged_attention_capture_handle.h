#ifndef INFINI_OPS_ASCEND_PAGED_ATTENTION_CAPTURE_HANDLE_H_
#define INFINI_OPS_ASCEND_PAGED_ATTENTION_CAPTURE_HANDLE_H_

#include <cstdint>
#include <functional>
#include <vector>

#include "handle.h"

namespace infini::ops {

// Supplies live KV lengths to Ascend vendor paged attention during capture.
// The recording owner retains the input storage, metadata and operator until
// the last replay completes. Each segment owns its own pre-launch updates.
class AscendPagedAttentionCaptureHandle final : public Handle {
 public:
  using Updates = std::vector<std::function<void()>>;

  AscendPagedAttentionCaptureHandle(const void* input,
                                    const std::vector<int64_t>& values,
                                    Updates& updates)
      : input(input), values(values), updates(updates) {}

  std::unique_ptr<Handle> Clone() const override {
    return std::make_unique<AscendPagedAttentionCaptureHandle>(*this);
  }

  const void* const input;
  const std::vector<int64_t>& values;
  Updates& updates;
};

}  // namespace infini::ops

#endif
