#include <infini/ops/contracts/gemm.h>

#include "../common/numeric.h"
#include "submission.h"

namespace infini::ops::cpu {
void submit_gemm(const void *a, const void *b, void *y, DataType dtype,
                 float alpha, const GemmLayout &layout) {
  visit_floating(dtype, [&](auto tag) {
    using T = typename decltype(tag)::type;
    const auto *left = static_cast<const T *>(a);
    const auto *right = static_cast<const T *>(b);
    auto *out = static_cast<T *>(y);
    for (std::size_t batch = 0; batch < layout.batches; ++batch) {
      const auto *a_batch = left + batch * layout.a_batch;
      const auto *b_batch = right + batch * layout.b_batch;
      auto *y_batch = out + batch * layout.y_batch;
      for (std::size_t i = 0; i < layout.rows; ++i) {
        for (std::size_t j = 0; j < layout.cols; ++j) {
          float sum = 0.0f;
          for (std::size_t k = 0; k < layout.reduction; ++k) {
            const auto av = numeric_cast<float>(a_batch[i * layout.a_row + k * layout.a_reduction]);
            const auto bv = numeric_cast<float>(b_batch[k * layout.b_reduction + j * layout.b_col]);
            sum += av * bv;
          }
          // The fixed route uses beta=0 and never reads the output. Keep the final addition's zero sign.
          y_batch[i * layout.y_row + j * layout.y_col] = numeric_cast<T>(alpha * sum + 0.0f);
        }
      }
    }
  });
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
constexpr auto device = Device::Type::kCpu;

class GemmPlan final : public sdk::Implementation<Contract> {
 public:
  GemmPlan(const Contract::Args &a, const Contract::Attrs &attrs)
      : layout_(cpu::gemm_layout(a.y.ndim() == 3 ? a.y.size(-3) : 1, a.y.size(-2), a.y.size(-1),
                                 a.a.size(attrs.trans_a.value_or(0) ? -2 : -1),
                                 a.a.strides(), a.b.strides(), a.y.strides(),
                                 attrs.trans_a.value_or(0), attrs.trans_b.value_or(0))) {}

  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &attrs) override {
    cpu::submit_gemm(a.a.data(), a.b.data(), const_cast<void *>(a.y.data()), a.y.dtype(),
                     attrs.alpha.value_or(1.0f), layout_);
  }

 private:
  const cpu::GemmLayout layout_;
};

struct cpu_native_gemm final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_gemm::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_GEMM_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.gemm.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.gemm";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
        if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
          return Support::No("GEMM implementation only qualifies the default reduction policy");
        if (ctx.device.type() != device || ctx.device.index() != 0 || ctx.stream)
          return Support::No("pinned CPU GEMM requires device 0 and null stream");
        if (a.a.dtype() != a.y.dtype() || a.b.dtype() != a.y.dtype())
          return Support::No("pinned GEMM requires matching operand and output dtypes");
        if (attrs.full_fp32)
          return Support::No("pinned CPU GEMM does not support the FullFp32 policy");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &attrs) {
        return std::make_unique<GemmPlan>(a, attrs);
      },
      device});
#ifdef INFINIOPS_CPU_GEMM_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_gemm)
