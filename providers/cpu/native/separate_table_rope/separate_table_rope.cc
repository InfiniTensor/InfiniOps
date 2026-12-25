#include <infini/ops/contracts/separate_table_rope.h>

#include "../common/numeric.h"
#include "math.h"
#include "submission.h"

namespace infini::ops::cpu {
void submit_separate_table_rope(const Tensor &x, const Tensor &positions, const Tensor &sine,
                                const Tensor &cosine, bool neox, const Tensor &y) {
  if (!x.numel())
    return;
  const auto rank = x.ndim();
  const separate_rope_cpu::Layout layout{
      rank == 4 ? x.size(0) : 1, x.size(rank - 3), x.size(rank - 2), x.size(-1) / 2, sine.size(0),
      rank == 4 ? static_cast<std::size_t>(x.stride(0)) : 0,
      static_cast<std::size_t>(x.stride(rank - 3)), static_cast<std::size_t>(x.stride(rank - 2)),
      rank == 4 ? static_cast<std::size_t>(y.stride(0)) : 0,
      static_cast<std::size_t>(y.stride(rank - 3)), static_cast<std::size_t>(y.stride(rank - 2)),
      positions.ndim() == 2, neox};
  visit_floating(x.dtype(), [&](auto data_tag) {
    using Data = typename decltype(data_tag)::type;
    using Compute = std::conditional_t<reduced_float<Data>, float, Data>;
    visit_numeric(positions.dtype(), [&](auto index_tag) {
      using Index = typename decltype(index_tag)::type;
      if constexpr (std::is_integral_v<Index>) {
        const auto load = [](Data value) { return numeric_cast<Compute>(value); };
        const auto store = [](Compute value) -> Data {
          if constexpr (std::is_same_v<Data, infini::rt::Float16>)
            return Data{separate_rope_cpu::legacy_f16(value)};
          else if constexpr (std::is_same_v<Data, infini::rt::BFloat16>)
            return Data{separate_rope_cpu::legacy_bf16(value)};
          else
            return value;
        };
        separate_rope_cpu::compute<Data, Index, Compute>(
            layout, static_cast<Data *>(const_cast<void *>(y.data())), static_cast<const Data *>(x.data()),
            static_cast<const Index *>(positions.data()), static_cast<const Data *>(sine.data()),
            static_cast<const Data *>(cosine.data()), load, store);
      } else {
        throw std::invalid_argument("CPU separate-table RoPE requires integer positions");
      }
    });
  });
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Contract = contracts::SeparateTableRope;
constexpr auto device = Device::Type::kCpu;

class SeparateTableRopePlan final : public sdk::Implementation<Contract> {
 public:
  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &attrs) override {
    cpu::submit_separate_table_rope(a.input, a.positions, a.sin_table, a.cos_table, attrs.is_neox, a.out);
  }
};

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
  if (ctx.device.type() != device || ctx.device.index() != 0 || ctx.stream)
    return Support::No("pinned CPU RoPE requires device 0 and null stream");
  if (a.out.numel() && (!a.input.data() || !a.positions.data() || !a.sin_table.data() ||
                       !a.cos_table.data() || !a.out.data()))
    return Support::No("pinned separate-table RoPE preparation requires storage");
  if (a.input.dtype() != a.sin_table.dtype() || a.input.stride(-1) != 1 || a.out.stride(-1) != 1 ||
      a.positions.stride(-1) != 1 ||
      (a.positions.ndim() == 2 && a.positions.stride(0) != static_cast<Tensor::Stride>(a.positions.size(1))) ||
      a.sin_table.stride(1) != 1 || a.cos_table.stride(1) != 1 ||
      a.sin_table.stride(0) != static_cast<Tensor::Stride>(a.sin_table.size(1)) ||
      a.cos_table.stride(0) != a.sin_table.stride(0))
    return Support::No("provider rejected metadata");
  return Support::Yes();
}

struct cpu_native_separate_table_rope final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_separate_table_rope::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_SEPARATE_TABLE_ROPE_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.separate_table_rope.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.separate_table_rope";
#endif
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<SeparateTableRopePlan>();
      },
      device});
#ifdef INFINIOPS_CPU_SEPARATE_TABLE_ROPE_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_separate_table_rope)
