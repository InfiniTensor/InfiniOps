#include "../../../common/matmul/layout.h"
#include "../common/numeric.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::matmul_detail;
constexpr auto device = Device::Type::kCpu;

class Product final : public sdk::Implementation<Op> {
  Layout layout;
public:
  explicit Product(const Op::Args &a) : layout(a) {}
  void execute(const Context &, const Op::Args &a, const Op::Attrs &) override {
    cpu::visit_floating(a.out.dtype(), [&](auto tag) {
      using T = typename decltype(tag)::type;
      const auto *x = static_cast<const T *>(a.input.data());
      const auto *y = static_cast<const T *>(a.other.data());
      auto *out = static_cast<T *>(const_cast<void *>(a.out.data()));
#pragma omp parallel for
      for (size_t i = 0; i < layout.count; ++i) {
        const auto pos = layout.offsets(i);
        float sum = 0;
        for (size_t j = 0; j < layout.k; ++j)
          sum += cpu::numeric_cast<float>(x[pos.lhs + j * layout.left_k]) *
                 cpu::numeric_cast<float>(y[pos.rhs + j * layout.right_k]);
        out[pos.dst] = cpu::numeric_cast<T>(sum);
      }
    });
  }
};

struct cpu_native_matmul final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_matmul::publish(sdk::Registry &registry) {
  constexpr auto id = "cpu.native.matmul";
  registry.add<Op>({id, Op::hash,
    [](const Context &ctx, const Op::Args &a, const Op::Attrs &) {
      if (ctx.device.type() != device || ctx.device.index() || ctx.stream)
        return Support::No("CPU Matmul requires CPU device 0 with no stream");
      return supported(a);
    },
    [](const Context &, const Op::Args &a, const Op::Attrs &) {
      return std::make_unique<Product>(a);
    }, device});
  registry.set_default<Op>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_matmul)
