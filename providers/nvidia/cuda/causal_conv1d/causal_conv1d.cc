#include <infini/ops/contracts/causal_conv1d.h>

#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::CausalConv1d;
using rules::state_pool_detail::pointer;
constexpr auto device = Device::Type::kNvidia;

std::size_t requests(const Contract::Args &args) {
  return args.cu_seqlens ? args.cu_seqlens->size(0) - 1 : args.input.size(0);
}

Support qualify(const Context &context, const Contract::Args &args) {
  if (args.weight.size(2) != 4 ||
      args.input.size(1) > std::size_t(std::numeric_limits<std::int64_t>::max() - 3) ||
      requests(args) >= std::size_t(std::numeric_limits<int>::max()) || args.input.size(2) > 65535)
    return Support::No("pinned causal convolution requires K4 and bounded history/grid");
  for (const auto *index : {pointer(args.cu_seqlens), pointer(args.initial_state_indices),
                            pointer(args.final_state_indices)})
    if (index && !index->IsContiguous())
      return Support::No("pinned causal convolution requires contiguous index storage");
  int current = -1;
  cudaDeviceProp property{};
  if (cudaGetDevice(&current) != cudaSuccess || current != context.device.index() ||
      cudaGetDeviceProperties(&property, current) != cudaSuccess || property.maxThreadsPerBlock < 1)
    return Support::No("pinned state provider requires the owning NVIDIA device and native block capability");
  return Support::Yes();
}

class CausalConvPlan final : public sdk::Implementation<Contract> {
public:
  CausalConvPlan(const Context &context, const Contract::Args &args)
      : requests_(requests(args)),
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

void register_causal_conv(sdk::Registry &registry) {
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

INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_causal_conv1d, register_causal_conv)
