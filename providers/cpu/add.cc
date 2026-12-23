#include <infini/ops/contracts/add.h>

namespace {
using namespace infini::ops;
class CpuAdd final : public sdk::Implementation<contracts::Add> {
public:
  void execute(const Context &, const contracts::Add::Args &args,
               const contracts::Add::Attrs &attrs) override {
    const auto *a = static_cast<const float *>(args.input.data());
    const auto *b = static_cast<const float *>(args.other.data());
    auto out = args.out;
    auto *output = static_cast<float *>(out.data());
    const auto alpha = static_cast<float>(attrs.alpha);
    for (std::size_t i = 0; i < out.numel(); ++i)
      output[detail::strided_offset(out, i)] =
          a[detail::broadcast_offset(args.input, out, i)] +
          alpha * b[detail::broadcast_offset(args.other, out, i)];
  }
};
sdk::Provider<contracts::Add> cpu_add() {
  return {
      "builtin.cpu.add.f32", contracts::Add::hash,
      [](const Context &, const contracts::Add::Args &,
         const contracts::Add::Attrs &) { return Support::Yes(); },
      [](const Context &, const contracts::Add::Args &,
         const contracts::Add::Attrs &) { return std::make_unique<CpuAdd>(); }};
}
} // namespace
INFINIOPS_REGISTER_PROVIDER(builtin_cpu_add, cpu_add)
