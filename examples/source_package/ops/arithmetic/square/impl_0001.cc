#include <infini/ops/contracts/square.h>
#include <infini/ops/source_provider.h>

namespace {
using namespace infini::ops;
using Op = contracts::Square;

struct Strided final : sdk::source::Implementation<Op, Strided> {
  static constexpr auto id = "example.cpu.square.strided";
  void execute(const Context &, const Op::Args &args, const Op::Attrs &) override {
    const auto *x = static_cast<const float *>(args.input.data());
    auto out = args.out;
    auto *y = static_cast<float *>(out.data());
    for (std::size_t i = 0; i < out.numel(); ++i) {
      const float value = x[detail::strided_offset(args.input, i)];
      y[detail::strided_offset(out, i)] = value * value;
    }
  }
};
} // namespace
INFINIOPS_REGISTER_PROVIDER_PRIMARY(example_square_strided, Strided::provider)
