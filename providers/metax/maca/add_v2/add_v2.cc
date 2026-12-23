#include <infini/ops/contracts/add_v2.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/add/submission.h"

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::AddV2;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

class AddPlan final : public sdk::Kernel<Contract> {
public:
  explicit AddPlan(const Contract::Args &args)
      : submission_(args.input, args.other, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    double alpha = attrs.alpha;
    if (args.input.dtype() == DataType::kFloat16)
      alpha = Caster<device>::Cast<float>(Caster<device>::Cast<__half>(alpha));
    else if (args.input.dtype() == DataType::kBFloat16)
      alpha = Caster<device>::Cast<float>(Caster<device>::Cast<__maca_bfloat16>(alpha));
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input.data(),
                    args.other.data(), const_cast<void *>(args.out.data()), alpha);
  }

private:
  cuda_style::AddSubmission<Backend> submission_;
};

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (args.out.dtype() != DataType::kFloat32 && args.out.dtype() != DataType::kFloat16 &&
      args.out.dtype() != DataType::kBFloat16 &&
      !(args.out.dtype() == DataType::kInt32 && attrs.alpha == 1))
    return Support::No("MetaX AddV2 requires FP32, FP16, BF16 or INT32 with alpha=1");
  constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (args.out.numel() > max_elements)
    return Support::No("MetaX AddV2 exceeds the kernel index range");
  if (args.out.numel() && args.out.data() &&
      (args.out.data() == args.input.data() || args.out.data() == args.other.data()))
    return Support::No("MetaX AddV2 requires disjoint output storage");
  int current = -1;
  if (Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
    return Support::No("MetaX AddV2 requires its owning device");
  return Support::Yes();
}

void register_add(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.add.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<AddPlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_add_v2, register_add)
