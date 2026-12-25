#include <infini/ops/contracts/silu_and_mul.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;
constexpr auto device = Device::Type::kCpu;

template <class T> class SiluAndMulPlan final : public sdk::Implementation<Contract> {
public:
  explicit SiluAndMulPlan(const Contract::Args &args)
      : layout_{args.out.numel(), args.out.size(-1), args.out.ndim(),
                args.input.IsContiguous(), args.out.IsContiguous()} {}

  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &) override {
    cpu::submit_silu_and_mul<T>(args.input.data(), const_cast<void *>(args.out.data()), layout_,
                                args.input.shape().data(), args.input.strides().data(),
                                args.out.shape().data(), args.out.strides().data());
  }

private:
  cpu::SiluAndMulLayout layout_;
};

std::unique_ptr<sdk::Kernel<Contract>> prepare_silu_and_mul(const Context &,
    const Contract::Args &args, const Contract::Attrs &) {
  switch (args.out.dtype()) {
  case DataType::kFloat32: return std::make_unique<SiluAndMulPlan<float>>(args);
  case DataType::kFloat64: return std::make_unique<SiluAndMulPlan<double>>(args);
  case DataType::kFloat16: return std::make_unique<SiluAndMulPlan<infini::rt::Float16>>(args);
  case DataType::kBFloat16: return std::make_unique<SiluAndMulPlan<infini::rt::BFloat16>>(args);
  default: throw std::invalid_argument("CPU packed SiLU requires a floating output");
  }
}

struct cpu_native_silu_and_mul final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_silu_and_mul::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_SILU_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.silu_and_mul.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.silu_and_mul";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &, const Contract::Attrs &) {
        return context.device.type() == device && context.device.index() == 0 && !context.stream
                   ? Support::Yes()
                   : Support::No("pinned CPU SiLU requires device 0 and null stream");
      },
      prepare_silu_and_mul, device});
#ifdef INFINIOPS_CPU_SILU_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_silu_and_mul)
