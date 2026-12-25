#include "submission.h"
#include "../common/numeric.h"
#include <cmath>

namespace infini::ops::cpu {
// Keep master 4d32ac4's storage round-trip before accumulating the variance.
void submit_residual_norm(const ResidualNorm::Args &a, float epsilon) {
  const auto width = a.input.size(-1);
  const auto rows = a.input.numel() / width;
  visit_floating(a.input.dtype(), [&](auto tag) {
    using T = typename decltype(tag)::type;
    auto *x = static_cast<T *>(const_cast<void *>(a.input.data()));
    auto *r = static_cast<T *>(const_cast<void *>(a.residual.data()));
    const auto *w = a.weight ? static_cast<const T *>(a.weight->data()) : nullptr;
#pragma omp parallel for
    for (size_t row = 0; row < rows; ++row) {
      auto *input = x + detail::strided_offset(a.input, row * width);
      auto *residual = r + detail::strided_offset(a.residual, row * width);
      float sum = 0;
      for (size_t j = 0; j < width; ++j) {
        residual[j] = numeric_cast<T>(numeric_cast<float>(input[j]) + numeric_cast<float>(residual[j]));
        const float value = numeric_cast<float>(residual[j]);
        sum += value * value;
      }
      const float inv = 1.f / std::sqrt(sum / static_cast<float>(width) + epsilon);
      for (size_t j = 0; j < width; ++j) {
        float value = numeric_cast<float>(residual[j]) * inv;
        if (w) value *= numeric_cast<float>(w[j * a.weight->stride(0)]);
        input[j] = numeric_cast<T>(value);
      }
    }
  });
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Op = cpu::ResidualNorm;
constexpr auto device = Device::Type::kCpu;
class Plan final : public sdk::Implementation<Op> {
public:
  void execute(const Context &, const Op::Args &a, const Op::Attrs &c) override {
    cpu::submit_residual_norm(a, c.epsilon);
  }
};

struct cpu_native_fused_add_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_fused_add_rms_norm::publish(sdk::Registry &registry) {
  constexpr auto id = "cpu.native.fused_add_rms_norm";
  registry.add<Op>({id, Op::hash,
    [](const Context &ctx, const Op::Args &a, const Op::Attrs &) {
      if (ctx.device.type() != device || ctx.device.index() || ctx.stream ||
          a.input.stride(-1) != 1 || a.residual.stride(-1) != 1)
        return Support::No("CPU residual RMS needs CPU 0, no stream and contiguous last axes");
      return Support::Yes();
    },
    [](const Context &, const Op::Args &, const Op::Attrs &) {
      return std::make_unique<Plan>();
    }, device});
  registry.set_default<Op>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_fused_add_rms_norm)
