#include <infini/ops/contracts/mul.h>

#include "submission.h"

#include <cstdint>
#include <limits>

namespace infini::ops::metax {

void MulSubmission::run(Backend::Stream stream, const void *input, const void *other,
                        void *out) const {
  implementation_.run(stream, input, other, out);
}

} // namespace infini::ops::metax

namespace {
using namespace infini::ops;
using Contract = contracts::Mul;
constexpr auto device = Device::Type::kMetax;

class MulPlan final : public sdk::Implementation<Contract> {
public:
  explicit MulPlan(const Contract::Args &args) : submission_(args.input, args.other, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<mcStream_t>(context.stream), args.input.data(),
                    args.other.data(), const_cast<void *>(args.out.data()));
  }

private:
  metax::MulSubmission submission_;
};

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  int current = -1;
  if (context.device.type() != device || mcGetDevice(&current) != mcSuccess ||
      current != context.device.index())
    return Support::No("MetaX Mul requires its owning device");
  const auto count = args.out.numel();
  if (count == 0)
    return Support::Yes();
  if (args.out.data() && (args.input.data() == args.out.data() || args.other.data() == args.out.data()))
    return Support::No("MetaX Mul requires disjoint output");
  constexpr auto index_limit = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  const auto block = RuntimeUtils<device>::GetOptimalBlockSize();
  int max_grid = 0, max_threads = 0;
  if (mcDeviceGetAttribute(&max_grid, mcDeviceAttributeMaxGridDimX, current) != mcSuccess ||
      mcDeviceGetAttribute(&max_threads, mcDeviceAttributeMaxThreadsPerBlock, current) != mcSuccess ||
      max_threads < block || max_grid <= 0 || count > index_limit ||
      (count - 1) / block + 1 > static_cast<std::size_t>(max_grid))
    return Support::No("MetaX Mul exceeds the supported launch range");
  return Support::Yes();
}

struct metax_maca_mul final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_mul::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.mul.0:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
                          [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
                            return std::make_unique<MulPlan>(args);
                          },
                          device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_mul)
