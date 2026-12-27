#include <infini/ops/contracts/relu.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../plan_metadata.h"
#include "../../../common/cuda_style/relu/submission.h"

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Relu;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class ReluPlan final : public sdk::Implementation<Contract> {
public:
  explicit ReluPlan(const Contract::Args &args)
      : submission_(args.input, args.out),
        exact_alias_layout_(args.input.strides() == args.out.strides()) {
    if (args.out.numel()) {
      rules::unary_detail::byte_span(args.input, input_bytes_);
      rules::unary_detail::byte_span(args.out, out_bytes_);
    }
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out, [&] {
      // Plan validation establishes that both ranges fit the address space.
      // Overlap must be evaluated against the live bindings after rebinding.
      const auto input = reinterpret_cast<std::uintptr_t>(args.input.data());
      const auto out = reinterpret_cast<std::uintptr_t>(args.out.data());
      if (input == out && exact_alias_layout_)
        return false;
      return input <= out ? out - input < input_bytes_ : input - out < out_bytes_;
    }, &context);
  }

private:
  cuda_style::ReluSubmission<Backend, nvidia::PlanMetadata> submission_;
  bool exact_alias_layout_;
  std::size_t input_bytes_ = 0;
  std::size_t out_bytes_ = 0;
};

struct nvidia_cuda_relu final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_relu::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_RELU_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.relu.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.relu";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
          return Support::No("NVIDIA ReLU requires its owning device");
        constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
        if (args.out.numel() > max_elements)
          return Support::No("pinned NVIDIA ReLU exceeds the kernel index range");
        if (!nvidia::PlanMetadata::accepts(static_cast<Backend::Stream>(context.stream)))
          return Support::No("NVIDIA stream does not belong to the current context");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<ReluPlan>(args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_RELU_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_relu)
