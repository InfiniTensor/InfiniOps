#include <infini/ops/graph_capture.h>
#include <infini/ops/pooling.h>

namespace infini::ops {

// The pinned compatibility profile only redirects these two paths when
// built with the separate Torch NPU allocator and value-only pooling support.
std::shared_ptr<GraphCaptureMemory> BeginGraphCaptureMemory(const infini::rt::Device &,
                                                           void *) {
  return nullptr;
}

bool TryMaxPool2dValues(infini::rt::TensorView, const std::vector<std::int64_t> &,
                        const std::vector<std::int64_t> &, const std::vector<std::int64_t> &,
                        const std::vector<std::int64_t> &, bool, infini::rt::TensorView, void *) {
  return false;
}

} // namespace infini::ops
