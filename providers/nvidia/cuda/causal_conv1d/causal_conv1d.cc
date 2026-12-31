#include <infini/ops/detail/device_properties.h>
#include <infini/ops/contracts/causal_conv1d.h>

#include "../../../common/cuda_style/causal_conv1d/domain.h"
#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::CausalConv1d;
using rules::state_pool_detail::pointer;
constexpr auto device = Device::Type::kNvidia;

Support qualify(const Context &context, const Contract::Args &args) {
  auto geometry = cuda_style::causal_conv::qualify_geometry(args.input, args.weight, args.cu_seqlens,
      args.initial_state_indices, args.final_state_indices);
  if (!geometry) return geometry;
  int current = -1;
  device_properties::LaunchLimits<cudaDeviceProp> property{};
  if (cudaGetDevice(&current) != cudaSuccess || current != context.device.index() ||
      !device_properties::read(property, current, cudaGetDeviceProperties, cudaSuccess) || property.maxThreadsPerBlock < 1)
    return Support::No("pinned state provider requires the owning NVIDIA device and native block capability");
  return Support::Yes();
}

class CausalConvPlan final : public sdk::Implementation<Contract> {
public:
  CausalConvPlan(const Context &context, const Contract::Args &args)
      : requests_(cuda_style::causal_conv::request_count(args.input, args.cu_seqlens)),
        layout_(nvidia_causal_conv::make_layout({&args.input, &args.weight, &args.conv_state,
            pointer(args.bias), pointer(args.cu_seqlens), pointer(args.initial_state_indices),
            pointer(args.final_state_indices), &args.out, pointer(args.final_conv_state)})) {
    nvidia_causal_conv::check_device(context.device.index());
  }

  // Preserve the fixed host replay policy for state writes.
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    nvidia_causal_conv::check_device(context.device.index());
    const auto data = [](const std::optional<Tensor> &tensor) {
      return tensor ? tensor->data() : nullptr;
    };
    nvidia_causal_conv::submit(static_cast<cudaStream_t>(context.stream), args.input.dtype(),
        requests_, layout_, {args.input.data(), args.weight.data(), args.conv_state.data(),
            data(args.bias), data(args.cu_seqlens), data(args.initial_state_indices),
            data(args.final_state_indices), args.out.data(), data(args.final_conv_state)});
  }

private:
  std::size_t requests_;
  nvidia_causal_conv::Layout layout_;
};

struct nvidia_cuda_causal_conv1d final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_causal_conv1d::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_CAUSAL_CONV_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.causal_conv1d.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.causal_conv1d";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return qualify(context, args);
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<CausalConvPlan>(context, args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_CAUSAL_CONV_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_causal_conv1d)
