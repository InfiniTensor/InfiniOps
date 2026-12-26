#include <infini/ops/contracts/safe_softmax.h>
#include "../../cuda/common/checked_context.cuh"
#include "../../../common/aten/tensor_view.h"

#include <ATen/ops/_safe_softmax.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

static_assert(_GLIBCXX_USE_CXX11_ABI == 1, "the pinned torch wheel requires the C++11 ABI");

namespace {
using namespace infini::ops;
using Op = contracts::SafeSoftmax;

struct Plan final : sdk::Implementation<Op> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.ndim() > 32 || a.input.numel() > INT32_MAX ||
        ctx.device.index() > std::numeric_limits<c10::DeviceIndex>::max())
      return Support::No("ATen CUDA SafeSoftmax exceeds the qualified index range");
    if (ctx.stream == CU_STREAM_LEGACY || ctx.stream == CU_STREAM_PER_THREAD)
      return Support::No("ATen CUDA requires a real external stream or nullptr");
    CUcontext owner = nullptr;
    auto valid = nvidia::checked_context(ctx, owner);
    if (!valid) return valid;
    CUstreamCaptureStatus status;
    const auto rc = cuStreamIsCapturing(static_cast<CUstream>(ctx.stream), &status);
    if (rc != CUDA_SUCCESS && rc != CUDA_ERROR_STREAM_CAPTURE_IMPLICIT)
      throw std::runtime_error("SafeSoftmax CUDA stream query failed");
    if (rc == CUDA_ERROR_STREAM_CAPTURE_IMPLICIT || status != CU_STREAM_CAPTURE_STATUS_NONE)
      return Support::No("ATen CUDA SafeSoftmax requires a non-capturing stream");

    // ATen's allocator is device-indexed. Do not let a secondary CUDA
    // context on that same ordinal use blocks from the primary context.
    const auto ordinal = static_cast<CUdevice>(ctx.device.index());
    unsigned flags = 0;
    int active = 0;
    if (cuDevicePrimaryCtxGetState(ordinal, &flags, &active) != CUDA_SUCCESS)
      throw std::runtime_error("SafeSoftmax primary context query failed");
    if (!active) return Support::No("ATen CUDA requires an active primary context");
    CUcontext primary = nullptr;
    if (cuDevicePrimaryCtxRetain(&primary, ordinal) != CUDA_SUCCESS)
      throw std::runtime_error("SafeSoftmax primary context retain failed");
    if (cuDevicePrimaryCtxRelease(ordinal) != CUDA_SUCCESS)
      throw std::runtime_error("SafeSoftmax primary context release failed");
    if (owner != primary) return Support::No("ATen CUDA requires the primary context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    if (!a.input.numel()) return;
    const auto index = static_cast<c10::DeviceIndex>(ctx.device.index());
    const auto stream = ctx.stream
        ? c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(ctx.stream), index)
        : c10::cuda::getDefaultCUDAStream(index);
    const c10::cuda::CUDAStreamGuard guard(stream);
    const c10::InferenceMode inference;
    const c10::Device device(c10::kCUDA, index);
    const auto input = aten::borrowed_view(a.input, device);
    auto out = aten::borrowed_view(a.out, device);
    // No out overload. The caching allocator sees allocation, final read and
    // release on the same guarded stream. Neither borrowed address is retained.
    const auto result = at::_safe_softmax(input, attrs.dim);
    out.copy_(result);
  }
};

struct nvidia_torch_cuda_safe_softmax {
  static void publish(sdk::Registry &registry);
};

void nvidia_torch_cuda_safe_softmax::publish(sdk::Registry &registry) {
  registry.add<Op>({"nvidia.torch_cuda.safe_softmax", Op::hash, Plan::supports,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<Plan>();
      }, Device::Type::kNvidia});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_torch_cuda_safe_softmax)
