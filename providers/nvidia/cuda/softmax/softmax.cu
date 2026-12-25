#include <infini/ops/contracts/softmax.h>

#include "../plan_metadata.h"
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/softmax/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Softmax;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class SoftmaxPlan final : public sdk::Implementation<Contract> {
public:
  SoftmaxPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input, normalize_axis(args.input, attrs.dim), args.out) {}
  Support binding_support(const Context &ctx) const override {
    return submission_.metadata().compatible(static_cast<cudaStream_t>(ctx.stream))
        ? Support::Yes() : Support::No("softmax context or stream mismatch");
  }
  bool capture_safe() const override { return true; }
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  static std::size_t normalize_axis(const Tensor &input, std::int64_t dim) {
    std::size_t axis = 0;
    if (!rules::reduction_detail::axis_index(input, dim, axis))
      throw std::invalid_argument("pinned NVIDIA Softmax axis is out of range");
    return axis;
  }

  cuda_style::SoftmaxSubmission<Backend, nvidia::PlanMetadata, true> submission_;
};

struct nvidia_cuda_softmax final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_softmax::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_SOFTMAX_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.softmax.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.softmax";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        int current = -1;
        if (context.device.type() != device ||
            Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index() ||
            !nvidia::PlanMetadata::accepts(static_cast<cudaStream_t>(context.stream)))
          return Support::No("NVIDIA Softmax requires its owning device");
        return cuda_style::softmax_domain(args.input, args.out, attrs.dim);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<SoftmaxPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_SOFTMAX_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_softmax)
