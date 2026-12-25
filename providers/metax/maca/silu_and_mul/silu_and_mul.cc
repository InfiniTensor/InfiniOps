#include <infini/ops/contracts/silu_and_mul.h>

#include "submission.h"

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;
constexpr auto device = Device::Type::kMetax;

class SiluAndMulPlan final : public sdk::Implementation<Contract> {
public:
  explicit SiluAndMulPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<mcStream_t>(context.stream), args.input, args.out);
  }

private:
  metax::SiluAndMulSubmission submission_;
};

struct metax_maca_silu_and_mul final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_silu_and_mul::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.metax.silu_and_mul.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("wrong provider device");
        if (args.out.dtype() == DataType::kFloat64)
          return Support::No("MetaX packed SiLU is qualified for float16, bfloat16 and float32");
        // The shared kernel computes the output thread index in 32 bits.
        constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
        if (args.out.numel() > max_elements)
          return Support::No("MetaX packed SiLU exceeds the launch index range");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<SiluAndMulPlan>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_silu_and_mul)
