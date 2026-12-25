#include <infini/ops/contracts/fill.h>

#include "../common/numeric.h"
#include "submission.h"

#include <cstring>

namespace infini::ops::cpu {
void submit_fill(double value, const Tensor &out) {
  if (!out.numel())
    return;
  visit_numeric(out.dtype(), [&](auto type) {
    using T = typename decltype(type)::type;
    const T scalar = numeric_cast<T>(value);
    auto *data = static_cast<std::byte *>(const_cast<void *>(out.data()));
    if (out.IsContiguous()) {
      for (std::size_t i = 0; i < out.numel(); ++i)
        std::memcpy(data + i * sizeof(T), &scalar, sizeof(T));
      return;
    }
    const auto shape = out.shape();
    const auto strides = out.strides();
    for (std::size_t i = 0; i < out.numel(); ++i) {
      const auto offset = strided_index(i, out.ndim(), shape.data(), strides.data());
      std::memcpy(data + offset * sizeof(T), &scalar, sizeof(T));
    }
  });
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Contract = contracts::Fill;
constexpr auto device = Device::Type::kCpu;

class FillPlan final : public sdk::Implementation<Contract> {
 public:
  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &attrs) override {
    cpu::submit_fill(attrs.value, a.out);
  }
};

struct cpu_native_fill final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_fill::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_FILL_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.fill.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.fill";
#endif
  registry.add<Contract>({id, Contract::hash,
      [](const Context &ctx, const Contract::Args &, const Contract::Attrs &) {
        if (ctx.device.type() != device || ctx.device.index() != 0 || ctx.stream)
          return Support::No("pinned CPU Fill requires device 0 and null stream");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<FillPlan>();
      }, device});
#ifdef INFINIOPS_CPU_FILL_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_fill)
