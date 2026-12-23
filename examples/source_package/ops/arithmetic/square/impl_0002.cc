#include <infini/ops/contracts/square.h>
#include <infini/ops/source_provider.h>

namespace {
using namespace infini::ops;
using Op = contracts::Square;

struct Contiguous final : sdk::source::Implementation<Op, Contiguous> {
  static constexpr auto id = "example.cpu.square.contiguous";
  static Support supports(const Context &, const Args &args, const Attrs &) {
    return args.input.IsContiguous() && args.out.IsContiguous()
               ? Support::Yes() : Support::No("contiguous tensors required");
  }
  void execute(const Context &, const Op::Args &args, const Op::Attrs &) override {
    const auto *x = static_cast<const float *>(args.input.data());
    auto out = args.out;
    auto *y = static_cast<float *>(out.data());
    for (std::size_t i = 0; i < out.numel(); ++i)
      y[i] = x[i] * x[i];
  }
};
} // namespace
INFINIOPS_REGISTER_PROVIDER_VARIANT(example_square_contiguous, Contiguous::provider)
