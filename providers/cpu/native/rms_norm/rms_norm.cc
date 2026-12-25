#include <infini/ops/contracts/rms_norm.h>

#include "../common/numeric.h"
#include "submission.h"

#include <cmath>

namespace infini::ops::cpu {
namespace {
template <class T>
void rms_norm(const void *input, const void *weight, void *out, float eps, RmsNormLayout layout) {
  const auto *src = static_cast<const T *>(input);
  const auto *scale = static_cast<const T *>(weight);
  auto *dst = static_cast<T *>(out);
  for (std::size_t batch = 0; batch < layout.batches; ++batch) {
    for (std::size_t head = 0; head < layout.heads; ++head) {
      const auto *in_row = src + batch * layout.input_batch + head * layout.input_head;
      auto *out_row = dst + batch * layout.out_batch + head * layout.out_head;
      float ss = 0;
      for (std::size_t k = 0; k < layout.width; ++k) {
        const auto value = numeric_cast<float>(in_row[k]);
        ss += value * value;
      }
      const float rms = 1.f / std::sqrt(ss / static_cast<float>(layout.width) + eps);
      for (std::size_t k = 0; k < layout.width; ++k) {
        out_row[k] = numeric_cast<T>(numeric_cast<float>(in_row[k]) *
                                     numeric_cast<float>(scale[k]) * rms);
      }
    }
  }
}
} // namespace

void submit_rms_norm(const void *input, const void *weight, void *out,
                     DataType dtype, float eps, RmsNormLayout layout) {
  switch (dtype) {
  case DataType::kFloat16: return rms_norm<infini::rt::Float16>(input, weight, out, eps, layout);
  case DataType::kBFloat16: return rms_norm<infini::rt::BFloat16>(input, weight, out, eps, layout);
  case DataType::kFloat32: return rms_norm<float>(input, weight, out, eps, layout);
  case DataType::kFloat64: return rms_norm<double>(input, weight, out, eps, layout);
  default: throw std::invalid_argument("CPU RMSNorm requires a floating-point dtype");
  }
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Contract = contracts::RmsNorm;
constexpr auto device = Device::Type::kCpu;

class RmsNormPlan final : public sdk::Implementation<Contract> {
 public:
  explicit RmsNormPlan(const Contract::Args &a)
      : layout_(cpu::rms_norm_layout(a.out.ndim() == 2 ? a.out.size(-2) : a.out.size(-3),
                                     a.out.ndim() == 2 ? 1 : a.out.size(-2), a.out.size(-1),
                                     a.input.strides(), a.out.strides())) {}

  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &attrs) override {
    cpu::submit_rms_norm(a.input.data(), a.weight.data(), const_cast<void *>(a.out.data()),
                         a.out.dtype(), attrs.eps, layout_);
  }

 private:
  const cpu::RmsNormLayout layout_;
};

struct cpu_native_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_rms_norm::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_RMS_NORM_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.rms_norm.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.rms_norm";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
        if (ctx.device.type() != device || ctx.device.index() != 0 || ctx.stream)
          return Support::No("pinned CPU RMSNorm requires device 0 and null stream");
        if (a.input.dtype() != a.weight.dtype())
          return Support::No("pinned CPU RMSNorm requires equal input/weight dtype");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<RmsNormPlan>(a);
      },
      device});
#ifdef INFINIOPS_CPU_RMS_NORM_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_rms_norm)
