#include <infini/ops/contracts/threshold_backward.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::ThresholdBackward;
__global__ void threshold_backward(const float *gradient, const float *other, float *out,
                                   std::size_t count, float threshold) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = other[i] <= threshold ? 0.0f : gradient[i];
}
class Plan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    const auto count = args.out.numel();
    if (!count) return;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / 256, 65535));
    threshold_backward<<<blocks, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<const float *>(args.input.data()), static_cast<const float *>(args.other.data()),
        static_cast<float *>(const_cast<void *>(args.out.data())), count,
        static_cast<float>(attrs.threshold));
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};
void register_provider(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.threshold_backward";
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
      if (ctx.device.type() != Device::Type::kNvidia)
        return Support::No("NVIDIA threshold backward requires an NVIDIA context");
      for (const auto *t : {&a.input, &a.other, &a.out})
        if (t->device() != ctx.device || t->dtype() != DataType::kFloat32 || !t->IsContiguous())
          return Support::No("NVIDIA threshold backward requires same-device contiguous FP32 tensors");
      int current = -1;
      if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
        return Support::No("NVIDIA threshold backward requires its owning current device");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); },
    Device::Type::kNvidia});
  registry.set_default<Contract>(Device::Type::kNvidia, id);
}
}
INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_threshold_backward, register_provider)
