#include <infini/ops/contracts/square.h>
#include <infini/ops/source_provider.h>

namespace {
using namespace infini::ops;
using Op = contracts::Square;

class Contiguous final : public sdk::Kernel<Op> {
public:
  void execute(const Context &, const Op::Args &args, const Op::Attrs &) override {
    const auto *x = static_cast<const float *>(args.input.data());
    auto out = args.out;
    auto *y = static_cast<float *>(out.data());
    for (std::size_t i = 0; i < out.numel(); ++i)
      y[i] = x[i] * x[i];
  }
};

sdk::Provider<Op> describe() {
  return {"example.cpu.square.contiguous", Op::hash,
          [](const Context &, const Op::Args &args, const Op::Attrs &) {
            return args.input.IsContiguous() && args.out.IsContiguous()
                       ? Support::Yes() : Support::No("contiguous tensors required");
          },
          [](const Context &, const Op::Args &, const Op::Attrs &) {
            return std::make_unique<Contiguous>();
          }};
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_VARIANT(example_square_contiguous, describe)
