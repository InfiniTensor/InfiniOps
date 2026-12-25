#include <infini/ops/contracts/rms_norm.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/rms_norm/submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::RmsNorm;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

class RmsNormPlan final : public sdk::Implementation<Contract> {
public:
  explicit RmsNormPlan(const Contract::Args &args, int block)
      : submission_(args.input, args.out, block) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input,
                    args.weight, attrs.eps, args.out);
  }

private:
  cuda_style::RmsNormSubmission<Backend> submission_;
};

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  const auto dtype = args.input.dtype();
  if ((dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
       dtype != DataType::kBFloat16) || args.weight.dtype() != dtype ||
      args.out.dtype() != dtype)
    return Support::No("MetaX RMSNorm requires matching float32, float16 or bfloat16 tensors");
  if (args.out.numel() == 0)
    return Support::No("fixed MetaX launcher empty-row domain is not qualified");
  const auto heads = args.out.ndim() == 3 ? args.out.size(1) : 1;
  constexpr auto max_rows = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (args.out.size(0) > max_rows / heads)
    return Support::No("MetaX RMSNorm exceeds the native row grid limit");
  int current = -1;
  if (Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
    return Support::No("MetaX RMSNorm requires its owning device");
  return Support::Yes();
}

struct metax_maca_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_rms_norm::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.rms_norm.0:") + Contract::hash;
  auto add = [&](const std::string &name, int block) {
    registry.add<Contract>({
        name, Contract::hash, supports,
        [block](const Context &, const Contract::Args &args, const Contract::Attrs &) {
          return std::make_unique<RmsNormPlan>(args, block);
        },
        device});
  };
  add(id, 0);
#ifdef INFINIOPS_TUNING_VARIANTS
  add("metax.maca.rms_norm.b128", 128);
#endif
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_rms_norm)
