#include <infini/ops/contracts/cast.h>

#include "../common/numeric.h"
#include "submission.h"

namespace infini::ops::cpu {
void submit_cast(const void *input, void *output, DataType from, DataType to,
                 std::size_t count, std::size_t rank, CastLayout in, CastLayout out) {
  visit_numeric(from, [&](auto source_type) {
    visit_numeric(to, [&](auto destination_type) {
      using In = typename decltype(source_type)::type;
      using Out = typename decltype(destination_type)::type;
      const auto *source = static_cast<const In *>(input);
      auto *destination = static_cast<Out *>(output);
#pragma omp parallel for
      for (std::size_t i = 0; i < count; ++i) {
        const auto read = in.contiguous ? i : strided_index(i, rank, in.shape, in.strides);
        const auto write = out.contiguous ? i : strided_index(i, rank, out.shape, out.strides);
        destination[write] = numeric_cast<Out>(source[read]);
      }
    });
  });
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Contract = contracts::Cast;
constexpr auto device = Device::Type::kCpu;

class CastPlan final : public sdk::Implementation<Contract> {
 public:
  explicit CastPlan(const Contract::Args &a)
      : input_(a.input), output_(a.out), count_(a.out.numel()),
        dense_input_(a.input.IsContiguous()), dense_output_(a.out.IsContiguous()) {}

  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &) override {
    cpu::submit_cast(a.input.data(), const_cast<void *>(a.out.data()), input_.dtype, output_.dtype,
                     count_, output_.shape.size(),
                     {input_.shape.data(), input_.strides.data(), dense_input_},
                     {output_.shape.data(), output_.strides.data(), dense_output_});
  }
 private:
  const TensorMetadata input_, output_;
  const std::size_t count_;
  const bool dense_input_, dense_output_;
};

struct cpu_native_cast final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_cast::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_CAST_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.cast.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.cast";
#endif
  registry.add<Contract>({id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
        if (ctx.device.type() != device || ctx.device.index() != 0 || ctx.stream)
          return Support::No("pinned CPU Cast requires device 0 and null stream");
        if (a.input.dtype() == DataType::kBool || a.out.dtype() == DataType::kBool)
          return Support::No("pinned CPU Cast does not qualify Bool conversion");
        if (a.out.numel() && a.input.ndim() != a.out.ndim() && !a.input.IsContiguous())
          return Support::No("pinned CPU Cast requires matching ranks for a strided input");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<CastPlan>(a);
      }, device});
#ifdef INFINIOPS_CPU_CAST_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_cast)
