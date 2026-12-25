#include <infini/ops/contracts/topk_sigmoid.h>
#include <infini/ops/contracts/topk_softmax.h>

#include "submission.h"

#include <limits>
#include <type_traits>

namespace {
using namespace infini::ops;
using SoftmaxContract = contracts::TopkSoftmax;
using SigmoidContract = contracts::TopkSigmoid;
constexpr auto device = Device::Type::kNvidia;

template <class Args>
Support qualify(const Args &args) {
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  const auto tokens = args.input.size(0);
  if (tokens > limit || args.input.size(1) > limit || args.weights.size(1) > limit ||
      (tokens && args.weights.size(1) > limit / tokens))
    return Support::No("pinned MoE routing dimensions exceed int32 launch bounds");
  for (const auto *tensor : {&args.input, &args.weights, &args.indices, &args.token_indices,
                             args.bias ? &*args.bias : nullptr, args.padding ? &*args.padding : nullptr}) {
    if (tensor && (!tensor->IsContiguous() || (tokens && !tensor->data())))
      return Support::No("pinned MoE routing requires contiguous storage");
  }
  return Support::Yes();
}

template <class Contract>
class TopkPlan final : public sdk::Implementation<Contract> {
  static constexpr bool is_softmax = std::is_same_v<Contract, SoftmaxContract>;

public:
  TopkPlan(const typename Contract::Args &args, const typename Contract::Attrs &attrs)
      : geometry_{args.input.device().index(), static_cast<std::int32_t>(args.input.size(0)),
                  static_cast<std::int32_t>(args.input.size(1)), static_cast<std::int32_t>(args.weights.size(1)),
                  args.input.dtype(), args.indices.dtype(), attrs.renormalize} {}

  bool capture_safe() const override { return is_softmax; }

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    const auto stream = static_cast<cudaStream_t>(context.stream);
    const auto buffers = nvidia_moe_topk::bind(args.input, args.bias, args.padding, args.weights,
                                             args.indices, args.token_indices);
    if constexpr (is_softmax)
      nvidia_moe_topk::submit_softmax(stream, geometry_, buffers, attrs.softcap, attrs.min_sum);
    else
      nvidia_moe_topk::submit_sigmoid(stream, geometry_, buffers, static_cast<float>(attrs.routed_scaling_factor));
  }

private:
  nvidia_moe_topk::Geometry geometry_;
};

template <class Contract>
void register_topk(sdk::Registry &registry, const char *name) {
#ifdef INFINIOPS_NVIDIA_MOE_TOPK_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.") + name + ".0:" + Contract::hash;
#else
  const auto id = std::string("nvidia.cuda.") + name;
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const typename Contract::Args &args, const typename Contract::Attrs &) {
        return qualify(args);
      },
      [](const Context &, const typename Contract::Args &args, const typename Contract::Attrs &attrs) {
        return std::make_unique<TopkPlan<Contract>>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_MOE_TOPK_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}

struct nvidia_cuda_moe_topk final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_moe_topk::publish(sdk::Registry &registry) {
  register_topk<SoftmaxContract>(registry, "topk_softmax");
  register_topk<SigmoidContract>(registry, "topk_sigmoid");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_moe_topk)
