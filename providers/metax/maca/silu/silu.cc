#include <infini/ops/contracts/silu.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/silu/submission.h"

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Silu;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  int current = -1;
  if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
      current != context.device.index())
    return Support::No("MetaX SiLU requires its owning device");
  const auto count = args.out.numel();
  if (count == 0)
    return Support::Yes();
  if (args.out.data() && args.input.data() == args.out.data())
    return Support::No("MetaX SiLU requires disjoint output");
  constexpr auto index_limit = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  const auto block = RuntimeUtils<device>::GetOptimalBlockSize();
  int max_grid = 0, max_threads = 0;
  if (mcDeviceGetAttribute(&max_grid, mcDeviceAttributeMaxGridDimX, current) != mcSuccess ||
      mcDeviceGetAttribute(&max_threads, mcDeviceAttributeMaxThreadsPerBlock, current) != mcSuccess ||
      max_threads < block || max_grid <= 0 || count > index_limit ||
      (count - 1) / block + 1 > static_cast<std::size_t>(max_grid))
    return Support::No("MetaX SiLU exceeds the supported launch range");
  return Support::Yes();
}

class SiluPlan final : public sdk::Implementation<Contract> {
public:
  explicit SiluPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  cuda_style::SiluSubmission<Backend> submission_;
};

struct metax_maca_silu final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_silu::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.silu.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<SiluPlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_silu)
