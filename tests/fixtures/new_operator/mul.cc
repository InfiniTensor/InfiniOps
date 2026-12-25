#include <infini/ops/contracts/example_mul.h>
namespace {
using namespace infini::ops;
class Multiply final : public sdk::Kernel<contracts::ExampleMul> {
public:
  void execute(const Context &, const contracts::ExampleMul::Args &args,
               const contracts::ExampleMul::Attrs &) override {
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
sdk::Provider<contracts::ExampleMul> multiply_provider() {
  return {"example.cpu.mul", contracts::ExampleMul::hash,
          [](const Context &, const contracts::ExampleMul::Args &,
             const contracts::ExampleMul::Attrs &) { return Support::Yes(); },
          [](const Context &, const contracts::ExampleMul::Args &,
             const contracts::ExampleMul::Attrs &) {
            return std::make_unique<Multiply>();
          }};
}
struct example_cpu_mul final {
  static void publish(sdk::Registry &registry) { registry.add(multiply_provider()); }
};
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, example_cpu_mul)
