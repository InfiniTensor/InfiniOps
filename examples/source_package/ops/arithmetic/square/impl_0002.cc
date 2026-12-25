#include <infini/ops/contracts/square.h>
#include <infini/ops/source_provider.h>

namespace {
using namespace infini::ops;
using Op = contracts::Square;

struct Impl final : sdk::Implementation<Op> {
  static Support supports(const Context &, const Args &args, const Attrs &) {
    if (args.input.dtype() != DataType::kFloat32)
      return Support::No("FP32 only");
    return args.input.IsContiguous() && args.out.IsContiguous()
               ? Support::Yes() : Support::No("contiguous tensors required");
  }
  void execute(const Context &, const Args &args, const Attrs &) override {
    const auto *x = static_cast<const float *>(args.input.data());
    auto out = args.out;
    auto *y = static_cast<float *>(out.data());
    for (std::size_t i = 0; i < out.numel(); ++i)
      y[i] = x[i] * x[i];
  }
};
} // namespace
INFINIOPS_IMPLEMENTATION(VARIANT, Impl)
