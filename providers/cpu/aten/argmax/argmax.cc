#include <infini/ops/contracts/argmax.h>

#include "../../../common/aten/reduction_execution.h"
#include "../../../common/aten/tensor_view.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Argmax;

class CpuAtenArgmaxPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const c10::Device cpu(c10::DeviceType::CPU);
    auto input = aten::borrowed_view(args.input, cpu);
    auto out = aten::borrowed_view(args.out, cpu);
    aten::argmax_out(out, input, attrs.dim, attrs.keepdim);
  }
};

struct cpu_aten_argmax final {
  static void publish(sdk::Registry &registry);
};

void cpu_aten_argmax::publish(sdk::Registry &registry) {
  const auto id = std::string("cpu.aten.argmax:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        const auto dtype = args.input.dtype();
        if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat32)
          return Support::No("ATen Argmax requires FP16, BF16 or FP32 input");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<CpuAtenArgmaxPlan>();
      }, Device::Type::kCpu});
  registry.set_default<Contract>(Device::Type::kCpu, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_aten_argmax)
