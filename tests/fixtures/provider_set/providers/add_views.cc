#include <infini/ops/contracts/add.h>

namespace provider_set_fixture {
using namespace infini::ops;
using Contract = contracts::Add;

class AddKernel final : public sdk::Kernel<Contract> {
public:
  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    std::size_t count = 1;
    for (auto size : args.out.shape())
      count *= size;
    auto out = args.out;
    for (std::size_t i = 0; i < count; ++i) {
      const auto a = static_cast<const float *>(args.input.data())[
          detail::broadcast_offset(args.input, out, i)];
      const auto b = static_cast<const float *>(args.other.data())[
          detail::broadcast_offset(args.other, out, i)];
      static_cast<float *>(out.data())[detail::strided_offset(out, i)] =
          a + static_cast<float>(attrs.alpha) * b;
    }
  }
};

void register_views(sdk::Registry &registry) {
  static unsigned calls = 0;
  if (++calls != 1)
    throw std::runtime_error("provider set invoked more than once");
  for (const auto *id : {"fixture.cpu.add.view_a", "fixture.cpu.add.view_b"}) {
    sdk::Provider<Contract> provider{
        id, Contract::hash,
        [](const Context &, const Contract::Args &, const Contract::Attrs &) {
          return Support::Yes();
        },
        [](const Context &, const Contract::Args &, const Contract::Attrs &) {
          return std::make_unique<AddKernel>();
        },
        Device::Type::kCpu};
    registry.add(std::move(provider));
  }
}
} // namespace provider_set_fixture

INFINIOPS_REGISTER_PROVIDER_SET(fixture_add_views,
                                provider_set_fixture::register_views)
