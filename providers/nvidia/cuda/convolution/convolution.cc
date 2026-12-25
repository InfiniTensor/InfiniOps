#include <infini/ops/contracts/convolution.h>

#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Convolution;
constexpr auto device = Device::Type::kNvidia;

Support qualify(const Context &ctx, const Contract::Args &a) {
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
      !nvidia::PlanMetadata::accepts(static_cast<cudaStream_t>(ctx.stream)))
    return Support::No("pinned spatial provider requires its owning NVIDIA device");
  int max_threads = 0, max_grid_x = 0;
  if (cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerBlock, current) != cudaSuccess ||
      cudaDeviceGetAttribute(&max_grid_x, cudaDevAttrMaxGridDimX, current) != cudaSuccess ||
      max_threads < 128 || max_grid_x < 1)
    return Support::No("pinned convolution device block capability is unavailable");
  const auto block = static_cast<std::size_t>(nvidia_convolution::block_size(max_threads));
  const auto outputs = a.out.numel();
  if (outputs > std::numeric_limits<unsigned int>::max() ||
      (outputs && (outputs - 1) / block + 1 > static_cast<std::size_t>(max_grid_x)))
    return Support::No("pinned convolution output exceeds the native grid/index domain");
  return Support::Yes();
}

class ConvolutionPlan final : public sdk::Implementation<Contract> {
public:
  ConvolutionPlan(const Contract::Args &a, const Contract::Attrs &at)
      : submission_(a.input, a.weight, a.bias, a.out, at.stride, at.padding, at.dilation, at.groups) {}

  Support binding_support(const Context &ctx) const override {
    return submission_.compatible(static_cast<cudaStream_t>(ctx.stream))
        ? Support::Yes() : Support::No("convolution context or stream mismatch");
  }
  bool capture_safe() const override { return true; }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(ctx.stream), a.input.data(), a.weight.data(),
                    a.bias ? a.bias->data() : nullptr, const_cast<void *>(a.out.data()));
  }

private:
  nvidia_convolution::Submission submission_;
};

struct nvidia_cuda_convolution final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_convolution::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_CONVOLUTION_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.convolution.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.convolution";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
        return qualify(ctx, args);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<ConvolutionPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_CONVOLUTION_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_convolution)
