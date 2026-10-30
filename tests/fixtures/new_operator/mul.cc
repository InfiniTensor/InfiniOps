#include <infini/ops/contracts/mul.h>
namespace {
using namespace infini::ops;
class Multiply final : public sdk::Kernel<contracts::Mul> {
public:
  void execute(const Context &, const contracts::Mul::Args &args,
               const contracts::Mul::Attrs &) override {
    const auto *a = static_cast<const float *>(args.input.data());
    const auto *b = static_cast<const float *>(args.other.data());
    auto out = args.out;
    auto *y = static_cast<float *>(out.data());
    for (std::size_t i = 0; i < out.numel(); ++i) {
      const float left = a[detail::broadcast_offset(args.input, out, i)];
      const float right = b[detail::broadcast_offset(args.other, out, i)];
      y[detail::strided_offset(out, i)] = left * right;
    }
  }
};
sdk::Provider<contracts::Mul> multiply_provider() {
  return {"example.cpu.mul", contracts::Mul::hash,
          [](const Context &, const contracts::Mul::Args &,
             const contracts::Mul::Attrs &) { return Support::Yes(); },
          [](const Context &, const contracts::Mul::Args &,
             const contracts::Mul::Attrs &) {
            return std::make_unique<Multiply>();
          }};
}
} // namespace
INFINIOPS_REGISTER_PROVIDER(example_cpu_mul, multiply_provider)
