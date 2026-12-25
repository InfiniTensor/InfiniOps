// A complete source extension: no private headers, contracts, tests or CMake.
#include <infini/ops/contracts/add.h>
#include <cmath>
#include <limits>
namespace {
using namespace infini::ops;
class ReverseAdd final : public sdk::Kernel<contracts::Add> {
public:
  void execute(const Context &, const contracts::Add::Args &args,
               const contracts::Add::Attrs &attrs) override {
    auto out = args.out;
    auto *y = static_cast<float *>(out.data());
    const auto *a = static_cast<const float *>(args.input.data());
    const auto *b = static_cast<const float *>(args.other.data());
    // Reverse traversal is independent from the built-in provider's loop.
    for (std::size_t remaining = out.numel(); remaining > 0; --remaining) {
      auto flat = remaining - 1;
      std::size_t ai = 0, bi = 0, yi = 0;
      for (std::size_t d = out.ndim(); d > 0; --d) {
        const auto coord = flat % out.size(d - 1);
        flat /= out.size(d - 1);
        yi += coord * static_cast<std::size_t>(out.stride(d - 1));
        if (d > out.ndim() - args.input.ndim()) {
          auto k = d - 1 - (out.ndim() - args.input.ndim());
          if (args.input.size(k) != 1)
            ai += coord * static_cast<std::size_t>(args.input.stride(k));
        }
        if (d > out.ndim() - args.other.ndim()) {
          auto k = d - 1 - (out.ndim() - args.other.ndim());
          if (args.other.size(k) != 1)
            bi += coord * static_cast<std::size_t>(args.other.stride(k));
        }
      }
      y[yi] = a[ai] + static_cast<float>(attrs.alpha) * b[bi];
    }
  }
};
sdk::Provider<contracts::Add> reverse_provider() {
  return {"external.cpu.add.reverse", contracts::Add::hash,
          [](const Context &ctx, const contracts::Add::Args &args,
             const contracts::Add::Attrs &attrs) {
            if (ctx.device.type() != Device::Type::kCpu || ctx.device.index() != 0 ||
                ctx.stream || args.out.dtype() != DataType::kFloat32)
              return Support::No("requires CPU 0 FP32 with no stream");
            if (!(std::abs(attrs.alpha) <= std::numeric_limits<float>::max()))
              return Support::No("requires a finite FP32 scale");
            return Support::Yes();
          },
          [](const Context &, const contracts::Add::Args &,
             const contracts::Add::Attrs &) {
            return std::make_unique<ReverseAdd>();
          },
          Device::Type::kCpu};
}
} // namespace
struct external_cpu_add_reverse final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    registry.add(reverse_provider());
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, external_cpu_add_reverse)
