#include <infini/ops/experimental/tuning_snapshot.h>

#include <iostream>

using namespace infini::ops;
namespace tuning = experimental::tuning;

namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class Exception, class Action>
void rejects(Action action, const char *message) {
  try {
    action();
  } catch (const Exception &error) {
    require(std::string(error.what()) == message, "unexpected failure reason");
    return;
  }
  throw std::runtime_error("expected failure");
}

struct Shape {
  int extent;
  std::size_t cache_hash() const { return 1; }
  bool operator==(const Shape &other) const { return extent == other.extent; }
};

template <int Operation> struct Contract {
  static constexpr const char *key =
      Operation == 0 ? "test.tuning.first@1" : "test.tuning.second@1";
  static constexpr const char *hash = key;
  using Args = int;
  using Attrs = int;
  using Metadata = Shape;

  static Metadata metadata(int extent) {
    if (extent <= 0)
      throw std::logic_error("metadata attempted on malformed arguments");
    return {extent};
  }
  static Support validate(const Context &, int extent, int, bool) {
    return extent > 0 ? Support::Yes() : Support::No("invalid extent");
  }
};

using First = Contract<0>;
using Second = Contract<1>;
struct Calls {
  int supports = 0;
  int prepares = 0;
  int runs = 0;
  int unsupported = 0;
  bool prepare_fails = false;
  bool run_fails = false;
};

template <class Op> struct Kernel final : sdk::Kernel<Op> {
  Calls &calls;
  explicit Kernel(Calls &value) : calls(value) {}
  void execute(const Context &, const int &, const int &) override {
    ++calls.runs;
    if (calls.run_fails)
      throw std::runtime_error("execute failed");
  }
};

template <class Op>
void add(sdk::Registry &registry, const char *id, Calls &calls) {
  sdk::Provider<Op> provider;
  provider.id = id;
  provider.contract_hash = Op::hash;
  provider.supports = [&calls](const Context &, int extent, int) {
    ++calls.supports;
    return extent == calls.unsupported ? Support::No("provider declined")
                                       : Support::Yes();
  };
  provider.prepare = [&calls](const Context &, int, int) {
    ++calls.prepares;
    if (calls.prepare_fails)
      throw std::runtime_error("prepare failed");
    return std::make_unique<Kernel<Op>>(calls);
  };
  registry.add(std::move(provider));
}

void test_target_admission() {
  Calls baseline, small, large;
  sdk::Registry registry;
  add<First>(registry, "default", baseline);
  add<First>(registry, "small", small);
  add<First>(registry, "large", large);
  registry.set_default<First>("default");
  registry.freeze();
  using Image = tuning::QualifiedImage;
  const auto type = Device::Type::kCpu;
  const Context a(Device(type, 0)), b(Device(type, 1));
  const tuning::DeviceTarget device_a{a.device, "vendor", "v1", "serial-1", 3, {"feature"}};
  const tuning::DeviceTarget device_b{b.device, "vendor", "v2", "serial-2", 1, {}};
  const auto scope = [](const tuning::DeviceTarget &t) {
    return tuning::Scope{t.environment("test-sdk"), tuning::ExecutionMode::DeviceGraph, 64};
  };
  const auto sa = scope(device_a), sb = scope(device_b);
  const std::vector<Image> images{
      {"large", type, "other", "v1", {}, 0, true},
      {"large", Device::Type::kNvidia, "vendor", "v1", {}, 0, true},
      {"large", type, "vendor", "v1", {"missing"}, 0, true},
      {"large", type, "vendor", "v1", {}, 65, true},
      {"large", type, "vendor", "v1", {}, 0, false},
      {"missing", type, "vendor", "v1", {}, 0, true},
      {"large", type, "vendor", "v2", {}, 64, true},
      {"small", type, "vendor", "v1", {"feature"}, 64, true}};
  tuning::SelectionSnapshot::Builder ba(registry, sa), bb(registry, sb);
  const auto admit = [&](auto &builder, const auto &target, const Context &ctx, int shape) {
    return bool(builder.template add_for_target<First>(registry, "test-sdk", target,
                                                      ctx, shape, 0, images));
  };
  require(!admit(ba, device_b, b, 1) && !admit(ba, device_a, b, 1),
          "wrong target or binding accepted");
  baseline.unsupported = 2;
  small.unsupported = 3;
  require(!admit(ba, device_a, a, 2) && !admit(ba, device_a, a, 3),
          "admission widened workload domain");
  require(admit(ba, device_a, a, 1) && large.supports == 0 && admit(bb, device_b, b, 1),
          "ineligible image reached provider or valid target rejected");
  require(!small.prepares && !large.prepares && !baseline.prepares,
          "admission must never create a plan");
  auto va = std::move(ba).finish(), vb = std::move(bb).finish();
  auto pa = va->prepare<First>(registry, sa, a, 1, 0);
  auto pb = vb->prepare<First>(registry, sb, b, 1, 0);
  auto replaced = device_a;
  ++replaced.context_generation;
  require(va->prepare<First>(registry, scope(replaced), a, 1, 0).provider_id() == "default",
          "context change reused previous target policy");
  require(va->prepare<First>(registry, sa, a, 1, 0, {"large"}).provider_id() == "large",
          "explicit provider overridden");
  require(pa.provider_id() == "small" && pb.provider_id() == "large",
          "different targets selected the same policy");
  const int before = small.prepares + large.prepares;
  for (int i = 0; i < 20; ++i) {
    pa.run(a, 1);
    pb.run(b, 1);
  }
  require(small.runs == 20 && large.runs == 20 && small.prepares + large.prepares == before,
          "target execution reentered preparation");
}

void test_selection() {
  Calls baseline, candidate, second;
  sdk::Registry registry;
  add<First>(registry, "baseline", baseline);
  add<First>(registry, "candidate", candidate);
  add<Second>(registry, "second", second);
  registry.set_default<First>("baseline");
  registry.freeze();

  const Context ctx(Device(Device::Type::kCpu, 0));
  const Context another_device(Device(Device::Type::kCpu, 1));
  const tuning::Scope scope{"verified-environment", tuning::ExecutionMode::DeviceGraph, 64};
  rejects<std::invalid_argument>(
      [&] { tuning::SelectionSnapshot::Builder unspecified(registry, {}); },
      "tuning requires a frozen registry and explicit scope");
  tuning::SelectionSnapshot::Builder builder(registry, scope);
  // Both contracts share the metadata type, with a deliberate hash collision.
  builder.add_qualified<First>(ctx.device, {1}, 7, {"candidate"});
  builder.add_qualified<First>(ctx.device, {2}, 7, {"uninstalled"});
  builder.add_qualified<First>(ctx.device, {3}, 7, {"candidate"});
  builder.add_qualified<First>(ctx.device, {4}, 7, {"candidate"});
  builder.add_qualified<Second>(ctx.device, {1}, 7, {"second"});
  rejects<std::invalid_argument>(
      [&] { builder.add_qualified<First>(ctx.device, {1}, 7, {"candidate"}); },
      "duplicate tuning decision");
  auto snapshot = std::move(builder).finish();
  rejects<std::logic_error>([&] { std::move(builder).finish(); },
                            "tuning snapshot is already frozen");

  auto chosen = snapshot->prepare<First>(registry, scope, ctx, 1, 7);
  require(chosen.provider_id() == "candidate", "qualified route missed");
  require(snapshot->prepare<Second>(registry, scope, ctx, 1, 7).provider_id() ==
              "second", "contract tables crossed");
  require(registry.prepare<First>(ctx, 1, 7).provider_id() == "baseline",
          "unwrapped registry changed");
  require(snapshot->prepare<First>(registry, scope, ctx, 1, 7, {"baseline"})
              .provider_id() == "baseline", "explicit policy lost");
  require(snapshot->prepare<First>(registry, scope, ctx, 2, 7).provider_id() ==
              "baseline", "uninstalled provider did not fall back");
  require(snapshot->prepare<First>(registry, scope, ctx, 5, 7).provider_id() ==
              "baseline", "hash collision matched another shape");
  require(snapshot->prepare<First>(registry, scope, ctx, 1, 8).provider_id() ==
              "baseline", "attributes crossed");
  require(snapshot->prepare<First>(registry, scope, another_device, 1, 7)
              .provider_id() == "baseline", "devices crossed");
  for (const auto &other : {
           tuning::Scope{"changed", scope.mode, 64},
           tuning::Scope{scope.environment, tuning::ExecutionMode::Eager, 64},
           tuning::Scope{scope.environment, scope.mode, 63}}) {
    require(snapshot->prepare<First>(registry, other, ctx, 1, 7).provider_id() ==
                "baseline", "scope mismatch matched a rule");
  }
  sdk::Registry other_registry;
  add<First>(other_registry, "baseline", baseline);
  other_registry.freeze();
  require(snapshot->prepare<First>(other_registry, scope, ctx, 1, 7).provider_id() ==
              "baseline", "registry identities crossed");
  require(snapshot->can_prepare<First>(registry, scope, ctx, 0, 7).reason ==
              "invalid extent", "metadata ran before validation");
  rejects<std::invalid_argument>(
      [&] { snapshot->prepare<First>(registry, scope, ctx, 0, 7); },
      "invalid extent");

  candidate.unsupported = 3;
  baseline.unsupported = 4;
  require(snapshot->prepare<First>(registry, scope, ctx, 3, 7).provider_id() ==
              "baseline", "candidate rejection did not fall back");
  require(snapshot->can_prepare<First>(registry, scope, ctx, 4, 7).reason ==
              "provider declined", "snapshot widened original support");
  rejects<std::invalid_argument>(
      [&] { snapshot->prepare<First>(registry, scope, ctx, 4, 7); },
      "provider declined");

  const int baseline_prepares = baseline.prepares;
  candidate.prepare_fails = true;
  rejects<std::runtime_error>(
      [&] { snapshot->prepare<First>(registry, scope, ctx, 1, 7); },
      "prepare failed");
  candidate.run_fails = true;
  rejects<std::runtime_error>([&] { chosen.run(ctx, 1); }, "execute failed");
  require(baseline.prepares == baseline_prepares && baseline.runs == 0,
          "a failed prepare or execute changed providers");
  candidate.run_fails = false;

  auto replacement = tuning::SelectionSnapshot::Builder(registry, scope).finish();
  snapshot.reset();
  auto new_plan = replacement->prepare<First>(registry, scope, ctx, 1, 7);
  const int baseline_supports = baseline.supports;
  const int candidate_supports = candidate.supports;
  const int prepares = baseline.prepares + candidate.prepares;
  for (int run = 0; run < 5; ++run) {
    chosen.run(ctx, 1);
    new_plan.run(ctx, 1);
  }
  require(candidate.runs == 6 && baseline.runs == 5,
          "replacement affected a previously prepared plan");
  // Strict Plan::run checks its existing provider's support once per execution.
  require(baseline.supports == baseline_supports + 5 &&
              candidate.supports == candidate_supports + 5 &&
              baseline.prepares + candidate.prepares == prepares,
          "executing a prepared plan reentered selection");
}
} // namespace

int main() {
  try {
    test_target_admission();
    test_selection();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
