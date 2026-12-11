#include <infini/ops/graph_capture.h>
#include <infini/ops/pooling.h>

#include "../../../providers/ascend/torch_npu/backend.h"
#include "../../../providers/ascend/torch_npu/max_pool2d/submission.h"

#include <stdexcept>

namespace infini::ops {
namespace {
class AscendCaptureMemory final : public GraphCaptureMemory {
public:
  AscendCaptureMemory(int device, void *stream)
      : pool_(infiniops_ascend_capture_pool_begin(device, stream)) {
    if (!pool_)
      throw std::runtime_error(infiniops_ascend_torch_error());
  }

  void EndCapture() override {
    if (infiniops_ascend_capture_pool_end(pool_) != 0)
      throw std::runtime_error(infiniops_ascend_torch_error());
  }

  ~AscendCaptureMemory() override { infiniops_ascend_capture_pool_release(pool_); }

private:
  InfiniOpsAscendCapturePool *const pool_;
};

} // namespace

std::shared_ptr<GraphCaptureMemory> BeginGraphCaptureMemory(const Device &device, void *stream) {
  if (device.type() != Device::Type::kAscend)
    return nullptr;
  return std::make_shared<AscendCaptureMemory>(device.index(), stream);
}

bool TryMaxPool2dValues(Tensor input, const std::vector<std::int64_t> &kernel_size,
                        const std::vector<std::int64_t> &stride,
                        const std::vector<std::int64_t> &padding,
                        const std::vector<std::int64_t> &dilation,
                        bool ceil_mode, Tensor output, void *stream) {
  if (input.device().type() != Device::Type::kAscend)
    return false;
  Context context(input.device());
  context.stream = stream;
  ascend::torch_npu::pool_values_and_copy(
      context, input, output, {kernel_size, stride, padding, dilation, ceil_mode});
  return true;
}
} // namespace infini::ops
