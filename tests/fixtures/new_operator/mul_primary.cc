#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/example_mul.h>
namespace {
using namespace infini::ops;
class Multiply final : public sdk::Implementation<contracts::ExampleMul> {
public:
  static constexpr std::string_view provider_id() { return "example.cpu.mul"; }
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
} // namespace
INFINIOPS_IMPLEMENTATION(PRIMARY, Multiply)
