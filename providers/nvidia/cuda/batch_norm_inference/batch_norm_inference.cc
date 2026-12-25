#include <infini/ops/contracts/batch_norm_inference.h>
#include "submission.h"
#include <cmath>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::BatchNormInference;

Support qualify(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  if (ctx.device.type() != Device::Type::kNvidia || a.input.ndim() != 4 || !a.input.numel())
    return Support::No("CUDA BatchNormInference requires nonempty rank-4 NVIDIA input");
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
    return Support::No("CUDA BatchNormInference requires the owning current device");
  for (const auto *t : {&a.input, &a.out, &a.mean, &a.variance,
                        a.scale ? &*a.scale : nullptr, a.bias ? &*a.bias : nullptr}) {
    if (t && (t->device() != ctx.device || t->dtype() != DataType::kFloat32 || !t->IsContiguous()))
      return Support::No("CUDA BatchNormInference requires contiguous FP32 tensors on one device");
  }
  const float epsilon = static_cast<float>(attrs.epsilon);
  if (!std::isfinite(epsilon) || (attrs.epsilon > 0 && epsilon == 0))
    return Support::No("CUDA BatchNormInference epsilon is not representable as FP32");
  const auto n = a.input.numel();
  if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("CUDA BatchNormInference exceeds its indexing domain");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    const auto channels = a.input.size(1);
    batch_norm_launch(static_cast<const float *>(a.input.data()), static_cast<const float *>(a.mean.data()),
      static_cast<const float *>(a.variance.data()), a.scale ? static_cast<const float *>(a.scale->data()) : nullptr,
      a.bias ? static_cast<const float *>(a.bias->data()) : nullptr,
      static_cast<float *>(const_cast<void *>(a.out.data())), a.input.numel(), channels,
      a.input.numel() / a.input.size(0) / channels, static_cast<float>(attrs.epsilon),
      static_cast<cudaStream_t>(ctx.stream));
  }
};

struct nvidia_cuda_batch_norm_inference final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_batch_norm_inference::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.batch_norm_inference";
  registry.add<Contract>({id, Contract::hash, qualify,
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); },
    Device::Type::kNvidia});
  registry.set_default<Contract>(Device::Type::kNvidia, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_batch_norm_inference)
