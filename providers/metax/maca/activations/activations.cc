#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/relu.h>
#include <infini/ops/contracts/sigmoid.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/gelu/submission.h"
#include "../../../common/cuda_style/relu/prepared_submission.h"
#include "../../../common/cuda_style/sigmoid/submission.h"

#include <cstdint>
#include <limits>
#include <type_traits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

template <class Contract, class Submission>
class ActivationPlan final : public sdk::Implementation<Contract> {
public:
  explicit ActivationPlan(const typename Contract::Args &args)
      : submission_(args.input, args.out) {}

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    const auto stream = static_cast<Backend::Stream>(context.stream);
    if constexpr (std::is_same_v<Contract, contracts::Gelu>)
      submission_.run(stream, args.input, args.out, {attrs.tanh_approximation});
    else if constexpr (std::is_same_v<Contract, contracts::Relu>)
      submission_.run(context, args.input, args.out);
    else
      submission_.run(stream, args.input, args.out);
  }

private:
  Submission submission_;
};

template <class Contract, class Submission>
void add_activation(sdk::Registry &registry, const char *physical_id) {
  const auto id = std::string(physical_id) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const typename Contract::Args &args,
         const typename Contract::Attrs &) {
        int current = -1;
        if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
            current != context.device.index())
          return Support::No("MetaX activation requires its owning device");
        constexpr auto limit = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
        if (args.out.numel() > limit)
          return Support::No("MetaX activation exceeds the kernel index range");
        return Support::Yes();
      },
      [](const Context &, const typename Contract::Args &args, const typename Contract::Attrs &) {
        return std::make_unique<ActivationPlan<Contract, Submission>>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}

struct metax_maca_activations final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_activations::publish(sdk::Registry &registry) {
  add_activation<contracts::Gelu, cuda_style::GeluSubmission<Backend, true>>(
      registry, "pilot.metax.gelu.0");
  add_activation<contracts::Relu, cuda_style::PreparedReluSubmission<Backend>>(
      registry, "pilot.metax.relu.0");
  add_activation<contracts::Sigmoid, cuda_style::SigmoidSubmission<Backend>>(
      registry, "pilot.metax.sigmoid.0");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_activations)
