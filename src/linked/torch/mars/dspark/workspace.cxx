#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include "../../../../common/dspark_workspace.h"
namespace infini::ops {
namespace allocator = c10::cuda::CUDACachingAllocator;
class Scratch final : public DsparkWorkspace {
  int device;
  at::cuda::MempoolId_t id = at::cuda::graph_pool_handle();
  bool active = true;

 public:
  Scratch(int index, void* stream) : device(index) {
    allocator::beginAllocateToPool(
        device, id, [stream](cudaStream_t s) { return (void*)s == stream; });
  }
  void finish() override {
    if (active) allocator::endAllocateToPool(device, id);
    active = false;
  }
  ~Scratch() override {
    finish();
    allocator::releasePool(device, id);
  }
};
std::unique_ptr<DsparkWorkspace> make_dspark_workspace(int device,
                                                       void* stream) {
  return std::make_unique<Scratch>(device, stream);
}
}  // namespace infini::ops
