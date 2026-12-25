#include <infini/ops/contracts/row_l2_normalize.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::RowL2Normalize;
constexpr auto device = Device::Type::kCpu;

template <class T> class RowL2NormalizePlan final : public sdk::Implementation<Contract> {
public:
  explicit RowL2NormalizePlan(const Contract::Args &args)
      : rows_(args.out.size(0)), cols_(args.out.size(1)) {}

  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    cpu::submit_row_l2_normalize<T>(args.input.data(), const_cast<void *>(args.out.data()),
                                    rows_, cols_, attrs.eps);
  }

private:
  std::size_t rows_, cols_;
};

std::unique_ptr<sdk::Kernel<Contract>> prepare_row_l2_normalize(
    const Context &, const Contract::Args &args, const Contract::Attrs &) {
  switch (args.out.dtype()) {
  case DataType::kFloat32: return std::make_unique<RowL2NormalizePlan<float>>(args);
  case DataType::kFloat16: return std::make_unique<RowL2NormalizePlan<infini::rt::Float16>>(args);
  case DataType::kBFloat16: return std::make_unique<RowL2NormalizePlan<infini::rt::BFloat16>>(args);
  default: throw std::invalid_argument("CPU RowL2Normalize requires FP32, FP16 or BF16");
  }
}

struct cpu_native_row_l2_normalize final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_row_l2_normalize::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_ROW_L2_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.row_l2_normalize.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.row_l2_normalize";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device || context.device.index() != 0 || context.stream)
          return Support::No("pinned row L2 normalization requires CPU device 0 and null stream");
        if (!cpu::row_l2_dense_storage_supported(args.input, args.out))
          return Support::No("pinned row L2 normalization requires contiguous aligned storage");
        return Support::Yes();
      },
      prepare_row_l2_normalize, device});
#ifdef INFINIOPS_CPU_ROW_L2_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_row_l2_normalize)
