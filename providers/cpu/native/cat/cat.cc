#include <infini/ops/contracts/cat.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
constexpr auto device = Device::Type::kCpu;

class CatPlan final : public sdk::Implementation<Contract> {
 public:
  CatPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : axis_(attrs.dim < 0 ? attrs.dim + static_cast<std::int64_t>(args.out.ndim()) : attrs.dim) {}

  void execute(const Context &, const Contract::Args &args, const Contract::Attrs &) override {
    cpu::submit_cat(args.inputs, axis_, args.out);
  }

 private:
  const std::size_t axis_;
};

struct cpu_native_cat final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_cat::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_CAT_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.cat.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.cat";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &, const Contract::Attrs &) {
        return ctx.device.type() == device && ctx.device.index() == 0 && !ctx.stream
            ? Support::Yes() : Support::No("CPU Cat requires device 0 and a null stream");
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<CatPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_CPU_CAT_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_cat)
