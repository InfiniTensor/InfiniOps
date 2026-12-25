#include <infini/ops/contracts/add.h>

#include "../common/numeric.h"
#include "submission.h"

namespace infini::ops::cpu {
void submit_add(const void *input, const void *other, void *out, DataType dtype,
                double alpha, std::size_t count, std::size_t rank, BinaryLayout layout) {
  visit_numeric(dtype, [&](auto type) {
    using T = typename decltype(type)::type;
    using Compute = std::conditional_t<reduced_float<T>, float, T>;
    const auto *a = static_cast<const T *>(input);
    const auto *b = static_cast<const T *>(other);
    auto *c = static_cast<T *>(out);
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (std::size_t i = 0; i < count; ++i) {
      const auto ai = layout.input_contiguous ? i : strided_index(i, rank, layout.shape, layout.input_strides);
      const auto bi = layout.other_contiguous ? i : strided_index(i, rank, layout.shape, layout.other_strides);
      const auto ci = layout.out_contiguous ? i : strided_index(i, rank, layout.shape, layout.out_strides);
      c[ci] = numeric_cast<T>(numeric_cast<Compute>(a[ai]) +
                            numeric_cast<Compute>(alpha) * numeric_cast<Compute>(b[bi]));
    }
  });
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Contract = contracts::Add;
constexpr auto device = Device::Type::kCpu;

class AddPlan final : public sdk::Implementation<Contract> {
 public:
  explicit AddPlan(const Contract::Args &a) : geometry_(a.input, a.other, a.out) {}

  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &attrs) override {
    cpu::submit_add(a.input.data(), a.other.data(), const_cast<void *>(a.out.data()),
                    geometry_.dtype(), attrs.alpha, geometry_.elements(), geometry_.rank(),
                    geometry_.layout());
  }

 private:
  const cpu::BinaryGeometry geometry_;
};

struct cpu_native_add final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_add::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_ADD_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.add.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.add";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &, const Contract::Attrs &) {
        return ctx.device.type() == device && ctx.device.index() == 0 && !ctx.stream
            ? Support::Yes() : Support::No("CPU Add requires device 0 and a null stream");
      },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<AddPlan>(a);
      },
      device});
#ifdef INFINIOPS_CPU_ADD_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_add)
