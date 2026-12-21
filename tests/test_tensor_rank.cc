#include "test-rank/cast.h"
#include "test-rank/copy.h"
#include "test-rank/cat.h"

#include <stdexcept>

using namespace infini::ops;

namespace {
void require(bool condition) {
  if (!condition) throw std::runtime_error("tensor stride cardinality regression");
}

template<class C>
void check(const Context &ctx, const typename C::Args &valid, const typename C::Args &bad) {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  int submissions = 0;
  struct Probe final : sdk::Kernel<C> {
    int &calls;
    explicit Probe(int &count) : calls(count) {}
    void execute(const Context &, const Args &, const Attrs &) override { ++calls; }
  };
  sdk::Registry registry;
  registry.add<C>({"probe", C::hash,
      [](const Context &, const Args &, const Attrs &) { return Support::Yes(); },
      [&](const Context &, const Args &, const Attrs &) { return std::make_unique<Probe>(submissions); }});
  registry.freeze();
  const auto support = registry.can_prepare<C>(ctx, bad, {});
  require(!support && support.reason == "shape/stride cardinality mismatch");
  auto plan = registry.prepare<C>(ctx, valid, {});
  try {
    plan.run(ctx, bad);
    throw std::runtime_error("accepted invalid rebind");
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()) == "shape/stride cardinality mismatch");
  }
  plan.run(ctx, valid);
  require(submissions == 1);
}
} // namespace

int main() {
  using Cast = contracts::Cast;
  using Copy = contracts::Copy;
  using Cat = contracts::Cat;
  const Context ctx(Device(Device::Type::kCpu, 0));
  constexpr auto fp32 = DataType::kFloat32;
  float x[4]{}, y[4]{};
  Tensor input(x, {2, 2}, fp32, ctx.device);
  Tensor out(y, {2, 2}, fp32, ctx.device);
  // A late malformed list entry must fail before any provider submission.
  float more[4]{}, extra[8]{};
  Tensor a(more, {2, 2}, fp32, ctx.device), b(extra, {4, 2}, fp32, ctx.device);
  for (const Tensor &bad : {Tensor(x, {2, 2}, fp32, ctx.device, {2}),
                            Tensor(x, {2, 2}, fp32, ctx.device, {2, 1, 1})}) {
    const Cast::Args cast{out, bad};
    const Copy::Args copy{bad, out};
    const Cat::Args list{{a, bad}, b};
    require(!rules::cast<1>(ctx, cast, Cast::Attrs{}, false, true));
    require(!rules::copy<1>(ctx, copy, Copy::Attrs{}, true, true));
    require(!rules::cat<1>(ctx, list, Cat::Attrs{}, true, true));
    check<Cast>(ctx, {out, input}, cast);
    check<Copy>(ctx, {input, out}, copy);
    check<Cat>(ctx, {{a, input}, b}, list);
    check<Cat>(ctx, {{out}, input}, {{out}, bad});
  }
}
