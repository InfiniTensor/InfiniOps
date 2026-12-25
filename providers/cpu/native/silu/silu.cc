#include <infini/ops/contracts/silu.h>

#include "../common/numeric.h"
#include "submission.h"

#include <cmath>

namespace infini::ops::cpu {
namespace {
template <class T>
void silu(const void *input, void *out, UnaryLayout layout) {
  using Compute = std::conditional_t<reduced_float<T>, float, T>;
  const auto *src = static_cast<const T *>(input);
  auto *dst = static_cast<T *>(out);
#pragma omp parallel for
  for (std::size_t i = 0; i < layout.elements; ++i) {
    const auto si = layout.input_contiguous ? i : strided_index(i, layout.rank, layout.input_shape, layout.input_strides);
    const auto di = layout.out_contiguous ? i : strided_index(i, layout.rank, layout.out_shape, layout.out_strides);
    const auto value = numeric_cast<Compute>(src[si]);
    const auto sigmoid = static_cast<Compute>(1.0 / (1.0 + std::exp(-static_cast<double>(value))));
    dst[di] = numeric_cast<T>(value * sigmoid);
  }
}
} // namespace

void submit_silu(const void *input, void *out, DataType dtype, UnaryLayout layout) {
  switch (dtype) {
  case DataType::kFloat16: return silu<infini::rt::Float16>(input, out, layout);
  case DataType::kBFloat16: return silu<infini::rt::BFloat16>(input, out, layout);
  case DataType::kFloat32: return silu<float>(input, out, layout);
  case DataType::kFloat64: return silu<double>(input, out, layout);
  default: throw std::invalid_argument("CPU SiLU requires a floating-point dtype");
  }
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Contract = contracts::Silu;
constexpr auto device = Device::Type::kCpu;

class SiluPlan final : public sdk::Implementation<Contract> {
 public:
  explicit SiluPlan(const Contract::Args &a) : geometry_(a.input, a.out) {}

  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &) override {
    cpu::submit_silu(a.input.data(), const_cast<void *>(a.out.data()), geometry_.dtype(), geometry_.layout());
  }

 private:
  const cpu::UnaryGeometry geometry_;
};

struct cpu_native_silu final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_silu::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_UNARY_SILU_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.silu.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.silu";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &, const Contract::Attrs &) {
        return ctx.device.type() == device && ctx.device.index() == 0 && !ctx.stream
            ? Support::Yes() : Support::No("CPU SiLU requires device 0 and a null stream");
      },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<SiluPlan>(a);
      },
      device});
#ifdef INFINIOPS_CPU_UNARY_SILU_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_silu)
