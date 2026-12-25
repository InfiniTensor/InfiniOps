#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/mul_scalar.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../plan_metadata.h"
#include "../../../common/cuda_style/mul/submission.h"
#include "scalar_submission.h"

#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;
using TensorContract = contracts::Mul;
using ScalarContract = contracts::MulScalar;
using cuda_style::mul_scalar::ScalarSubmission;

class MulPlan final : public sdk::Implementation<TensorContract> {
public:
  explicit MulPlan(const TensorContract::Args &args)
      : submission_(args.input, args.other, args.out) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const TensorContract::Args &args,
               const TensorContract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input.data(),
                    args.other.data(), const_cast<void *>(args.out.data()));
  }

private:
#ifdef INFINIOPS_NVIDIA_MUL_FROZEN_PROFILE
  cuda_style::MulSubmission<Backend, nvidia::PlanMetadata> submission_;
#else
  cuda_style::MulSubmission<Backend, nvidia::PlanMetadata, true> submission_;
#endif
};

class ScalarPlan final : public sdk::Implementation<ScalarContract> {
public:
  ScalarPlan(const ScalarContract::Args &args, const ScalarContract::Attrs &attrs)
      : submission_(args.input, attrs.alpha, args.out) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const ScalarContract::Args &args,
               const ScalarContract::Attrs &attrs) override {
    nvidia::PlanMetadata::check_launch();
    submission_.Run(args.input, attrs.alpha, args.out, static_cast<Backend::Stream>(context.stream));
    nvidia::PlanMetadata::check_launch();
  }

private:
  ScalarSubmission submission_;
};

struct nvidia_cuda_mul final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_mul::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_MUL_FROZEN_PROFILE
  const std::string physical_id = "lm.native.nvidia.mul.0:";
  const auto tensor_id = physical_id + TensorContract::hash;
  const auto scalar_id = physical_id + ScalarContract::hash;
#else
  const std::string tensor_id = "nvidia.cuda.mul";
  const std::string scalar_id = "nvidia.cuda.mul_scalar";
#endif
  registry.add<TensorContract>({
      tensor_id, TensorContract::hash,
      [](const Context &context, const TensorContract::Args &args, const TensorContract::Attrs &) {
        int current = -1;
        if (context.device.type() != device ||
            Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
          return Support::No("NVIDIA tensor Mul requires its owning device");
        constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
        if (args.out.numel() > max_elements)
          return Support::No("pinned NVIDIA tensor Mul exceeds the kernel index range");
        if (args.out.numel() && args.out.data() &&
            (args.out.data() == args.input.data() || args.out.data() == args.other.data()))
          return Support::No("pinned NVIDIA tensor Mul requires disjoint output storage");
        if (!nvidia::PlanMetadata::accepts(static_cast<Backend::Stream>(context.stream)))
          return Support::No("NVIDIA stream does not belong to the current context");
        return Support::Yes();
      },
      [](const Context &, const TensorContract::Args &args, const TensorContract::Attrs &) {
        return std::make_unique<MulPlan>(args);
      },
      device});
  registry.add<ScalarContract>({
      scalar_id, ScalarContract::hash,
      [](const Context &context, const ScalarContract::Args &args, const ScalarContract::Attrs &attrs) {
        if (!nvidia::PlanMetadata::accepts(static_cast<Backend::Stream>(context.stream)))
          return Support::No("NVIDIA scalar Mul requires its owning stream");
        return ScalarSubmission::supports(args.input, attrs.alpha, args.out)
                   ? Support::Yes()
                   : Support::No("provider rejected metadata");
      },
      [](const Context &, const ScalarContract::Args &args, const ScalarContract::Attrs &attrs) {
        return std::make_unique<ScalarPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_MUL_FROZEN_PROFILE
  registry.set_default<TensorContract>(device, tensor_id);
  registry.set_default<ScalarContract>(device, scalar_id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_mul)
