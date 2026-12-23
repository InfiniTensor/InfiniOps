#include <infini/ops/contracts/square.h>
#include <infini/ops/source_provider.h>

namespace {
using namespace infini::ops;
using Op = contracts::Square;

class Strided final : public sdk::Kernel<Op> {
public:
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

sdk::Provider<Op> describe() {
  return {"example.cpu.square.strided", Op::hash,
          [](const Context &, const Op::Args &, const Op::Attrs &) { return Support::Yes(); },
          [](const Context &, const Op::Args &, const Op::Attrs &) {
            return std::make_unique<Strided>();
          }};
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_PRIMARY(example_square_strided, describe)
