#include <infini/ops/experimental/session.h>
#include "../tuning/selection.h"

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
  static inline int prepared_checks = 0;
  static inline int snapshots = 0;

  static Metadata metadata(int extent) {
    ++snapshots;
    if (extent <= 0)
      throw std::logic_error("metadata attempted on malformed arguments");
    return {extent};
  }
  static Support validate(const Context &, int extent, int, bool execution) {
    if (!execution)
      ++prepared_checks;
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
  bool captures = false;
  std::size_t scratch = 0;
};

template <class Op> struct Kernel final : sdk::Kernel<Op> {
  Calls &calls;
  explicit Kernel(Calls &value) : calls(value) {}
  bool capture_safe() const override { return calls.captures; }
  std::size_t workspace_size_in_bytes() const override { return calls.scratch; }
  void execute(const Context &, const int &, const int &) override {
    ++calls.runs;
    if (calls.run_fails)
      throw std::runtime_error("execute failed");
  }
};

template <class Op>
void add(sdk::Registry &registry, const char *id, Calls &calls,
         std::optional<Device::Type> device = {}) {
  sdk::Provider<Op> provider;
  provider.device = device;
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

int drains = 0;
void drain(const Context &) noexcept { ++drains; }

void test_session() {
  using namespace tuning;
  const auto cpu = Device::Type::kCpu;
  const Context ctx(Device(cpu, 0));
  Calls original, candidate, alternative;
  sdk::Registry registry;
  add<First>(registry, "original", original, cpu);
  add<First>(registry, "tuned", candidate, cpu);
  add<Second>(registry, "only", alternative, cpu);
  rejects<std::invalid_argument>([&] { registry.freeze_with_candidates({"typo"}); },
                                 "unknown alternative provider: typo");
  registry.freeze_with_candidates({"tuned", "only"});
  require(registry.prepare<First>(ctx, 1, 0).provider_id() == "original" &&
              !registry.can_prepare<Second>(ctx, 1, 0),
          "alternatives changed inferred defaults");
  sdk::Registry mixed;
  add<First>(mixed, "portable", original);
  add<First>(mixed, "specialized", candidate, cpu);
  mixed.freeze_with_candidates({"specialized"});
  require(mixed.prepare<First>(ctx, 1, 0).provider_id() == "portable",
          "specialized alternative shadowed the portable default");
  const DeviceTarget target{ctx.device, "rt", "arch", "device", 1, {}};
  const MeasurementProfile hot{Lifetime::Retained, Objective::Latency, 5, 1};
  const MeasurementProfile fresh{Lifetime::PerCall, Objective::Latency, 5, 1};
  const auto scope = hot.scope(target, "sdk", ExecutionMode::Eager, 8);
  const auto cold = fresh.scope(target, "sdk", ExecutionMode::Eager, 8);
  require(!(scope == cold), "measurement regimes collapsed");
  rejects<std::invalid_argument>([&] {
    hot.scope(target, "sdk", ExecutionMode::DeviceGraph, 8);
  }, "inconsistent measurement scope");
  {
    sdk::Registry composed;
    composed.add_composed<First>("composed", cpu,
        [](const Context &, int, int) { return Support::Yes(); },
        [](const auto &, const Context &, int, int) { return Support::Yes(); },
        [&](const auto &, const Context &, int, int) { return std::make_unique<Kernel<First>>(original); });
    add<First>(composed, "other", alternative, cpu);
    composed.freeze_with_candidates({"other"});
    SnapshotPublication pub(composed, scope);
    SelectionSnapshot::Builder rules(composed, scope);
    require(!rules.add_for_target<First>(composed, hot.deployment_id("sdk"), target, ctx,
        1, 0, {QualifiedImage{"other", cpu, "rt", "arch", {}, 0, false}}),
        "composition admitted for detached replacement");
    rules.add_qualified<First>(ctx.device, {1}, 0, {"other"});
    require(pub.publish(0, {1, std::move(rules).finish()}), "publish failed");
    SelectionSession check(composed, scope, drain, &pub);
    require(check.probe<First>(ctx, 1, 0).route == Route::Product &&
            check.prepare<First>(ctx, 1, 0).provider_id() == "composed",
            "probe and prepare disagree on composed default");
  }
  SnapshotPublication publication(registry, scope);
  SelectionSnapshot::Builder b(registry, scope);
  b.add_qualified<First>(ctx.device, {1}, 0, {"tuned"});
  auto snapshot = std::move(b).finish();
  require(publication.publish(0, {1, snapshot}), "publish failed");
  SelectionSession live(registry, scope, drain, &publication);
  require(!live.probe<Second>(ctx, 1, 0, {}, {"only"}).eligible,
          "an arbitrary provider expanded coverage as a decomposition");
  SelectionSession mismatch(registry, cold, drain, &publication);
  require(mismatch.prepare<First>(ctx, 1, 0).provider_id() == "original",
          "another measurement regime used");
  const int before = candidate.supports;
  require(live.probe<First>(ctx, 1, 0).route == Route::Tuned &&
              candidate.supports == before + 1 && !candidate.prepares,
          "probe should check the candidate once without preparing it");
  require(live.prepare<First>(ctx, 2, 0).provider_id() == "original" &&
              live.prepare<First>(ctx, 1, 0, {"original"}).provider_id() == "original",
          "miss or explicit override changed");
  First::prepared_checks = First::snapshots = 0;
  const int original_supports = original.supports;
  const int tuned_supports = candidate.supports;
  auto plan = live.prepare<First>(ctx, 1, 0);
  require(First::prepared_checks == 1 && First::snapshots == 1 &&
              original.supports == original_supports + 1 &&
              candidate.supports == tuned_supports + 1,
          "automatic preparation repeated validation, metadata or provider checks");
  auto empty = SelectionSnapshot::Builder(registry, scope).finish();
  require(publication.publish(1, {2, empty}) && !publication.publish(1, {3, snapshot}),
          "invalid publication ordering");
  SelectionSession next(registry, scope, drain, &publication);
  require(live.generation() == 1 && next.generation() == 2 &&
              next.prepare<First>(ctx, 1, 0).provider_id() == "original" &&
              live.prepare<First>(ctx, 1, 0).provider_id() == "tuned",
          "request did not pin the snapshot");
  const int baseline_checks = original.supports;
  const int prepares = candidate.prepares;
  for (int i = 0; i < 100; ++i)
    plan.call(ctx, 1);
  require(candidate.runs == 100 && candidate.prepares == prepares &&
              original.supports == baseline_checks + 100, "hot calls must check original eligibility");
  candidate.scratch = 9;
  const auto fallback_count = original.prepares;
  rejects<std::invalid_argument>([&] { live.prepare<First>(ctx, 1, 0); },
                                 "prepared plan exceeds workspace budget");
  require(original.prepares == fallback_count, "rejected plan retried");
  candidate.scratch = 0;
  const Scope graph{"test", ExecutionMode::DeviceGraph, 8};
  SelectionSession fixed(registry, graph, drain);
  rejects<std::invalid_argument>([&] { fixed.prepare<First>(ctx, 1, 0); },
                                 "prepared plan cannot be captured");
  rejects<std::invalid_argument>([&] { fixed.prepare<First>(ctx, 1, 0, {"tuned"}); },
                                 "prepared plan cannot be captured");
  require(drains == 3, "rejected plans must drain");
  candidate.captures = true;
  require(fixed.prepare<First>(ctx, 1, 0, {"tuned"}).capture_safe(),
          "capture-safe plan rejected");
  {
    auto site = live.bind<First>(ctx, 1, 0);
    require(site.provider_id() == "tuned", "site lost session choice");
    original.unsupported = 1;
    const auto before = candidate.runs;
    rejects<std::invalid_argument>([&] { plan.call(ctx, 1); }, "provider declined");
    require(!plan.run_if_supported(ctx, 1, 0), "invalid replacement submitted");
    rejects<std::invalid_argument>([&] { site.call(ctx, 1); }, "provider declined");
    require(candidate.runs == before, "replacement widened original support on rebind");
    original.unsupported = 0;
  }
  rejects<std::invalid_argument>([&] { fixed.bind<First>(ctx, 1, 0); },
                                 "graph owners must retain the prepared plan");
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
  small.unsupported = 1;
  require(va->prepare<First>(registry, sa, a, 1, 0).provider_id() == "default",
          "resolved preference reused stale candidate support");
  small.unsupported = 0;
  baseline.unsupported = 1;
  rejects<std::invalid_argument>([&] { va->prepare<First>(registry, sa, a, 1, 0); },
                                 "provider declined");
  baseline.unsupported = 0;
  auto choice = registry.resolve_preference<First>(a, {"small"});
  auto reuse = [&](const Shape &) { return &choice; };
  require(registry.prepare_preferred<First>(b, 1, 0, reuse).provider_id() == "default",
          "preference escaped its device");
  sdk::Registry other;
  add<First>(other, "other", baseline);
  other.freeze();
  require(other.prepare_preferred<First>(a, 1, 0, reuse).provider_id() == "other",
          "preference escaped its registry");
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

void test_selector_boundary() {
  const Context ctx(Device(Device::Type::kCpu, 0));
  sdk::Registry registry, foreign;
  Calls original, alt;
  for (auto *reg : {&registry, &foreign}) {
    add<First>(*reg, "base", original);
    add<First>(*reg, "alt", alt);
    reg->set_default<First>("base");
  }
  foreign.freeze();
  int selectors = 0;
  registry.install_selector<First>(ctx.device.type(),
      [&](const sdk::Registry &reg, const Context &c, int x, int a,
          sdk::Use, std::optional<bool>) {
        ++selectors;
        const auto &owner = x == 2 ? foreign : reg;
        return owner.prepare_fixed<First>(c, x, a + (x == 3), {"alt"});
      });
  registry.freeze();
  original.unsupported = 1;
  require(!registry.can_prepare<First>(ctx, 1, 0), "unsupported baseline");
  rejects<std::invalid_argument>([&] { registry.prepare<First>(ctx, 1, 0); }, "provider declined");
  require(selectors == 0 && alt.prepares == 0, "ineligible selector ran");
  original.unsupported = 0;
  rejects<std::invalid_argument>([&] { registry.prepare<First>(ctx, 2, 0); },
                                 "selector returned a foreign plan");
  rejects<std::invalid_argument>([&] { registry.prepare<First>(ctx, 3, 0); },
                                 "selector returned an incompatible plan");
  auto selected = registry.prepare<First>(ctx, 1, 0);
  require(selected.provider_id() == "alt", "valid selector was ignored");
  original.unsupported = 1;
  require(!selected.run_if_supported(ctx, 1, 0) && !alt.runs,
          "custom selector lost baseline guard");
  auto forced = registry.prepare<First>(ctx, 1, 0, {"alt"});
  forced.run(ctx, 1);
  require(alt.runs == 1, "explicit choice inherited baseline constraint");
}

void test_immediate_preferences() {
  const auto cpu = Device::Type::kCpu;
  const Context ctx(Device(cpu, 0));
  sdk::Registry registry;
  Calls original, fast;
  add<First>(registry, "base", original, cpu);
  add<First>(registry, "measured", fast, cpu);
  registry.set_default<First>("base");
  int decisions = 0;
  registry.install_immediate_preference<First>(cpu, {"measured"}, [&](int x, int v) {
    ++decisions;
    return x == 4 && v == 1;
  });
  registry.freeze();
  rejects<std::invalid_argument>([&] { registry.invoke<First>(ctx, 0, 1); }, "invalid extent");
  registry.invoke<First>(ctx, 4, 1, {"base"});
  require(decisions == 0 && original.runs == 1, "preference ran for invalid or pinned input");
  auto retained = registry.prepare<First>(ctx, 4, 1);
  require(retained.provider_id() == "base", "retained plan was redirected");
  require(!registry.try_automatic<First>(ctx, 4, 1, sdk::Use::Cached, true),
          "preference changed a capture");
  registry.invoke<First>(ctx, 4, 1);
  require(fast.runs == 1 && original.prepares == 2, "immediate preference prepared the baseline");
  registry.invoke<First>(ctx, 4, 2);
  fast.unsupported = 4;
  registry.invoke<First>(ctx, 4, 1);
  require(original.runs == 3 && fast.runs == 1, "miss did not use the baseline");
  fast.unsupported = 0;
  original.unsupported = 4;
  rejects<std::invalid_argument>([&] { registry.invoke<First>(ctx, 4, 1); }, "provider declined");
  original.unsupported = 0;
  fast.prepare_fails = true;
  rejects<std::runtime_error>([&] { registry.invoke<First>(ctx, 4, 1); }, "prepare failed");
  fast.prepare_fails = false;
  fast.run_fails = true;
  rejects<std::runtime_error>([&] { registry.invoke<First>(ctx, 4, 1); }, "execute failed");
  require(original.runs == 3 && fast.runs == 2, "provider failure was retried");

  sdk::Registry absent;
  add<First>(absent, "base", original, cpu);
  absent.install_immediate_preference<First>(cpu, {"missing"}, [](int, int) { return true; });
  absent.freeze();
  absent.invoke<First>(ctx, 4, 1);
  require(original.runs == 4, "missing preference lost the default");

  sdk::Registry extended;
  Calls primary, alternate, preferred;
  primary.unsupported = 4;
  extended.add_composed<First>(
      "primary", cpu,
      [&](const Context &, int x, int) {
        return x == primary.unsupported ? Support::No("provider declined") : Support::Yes();
      },
      [](const sdk::Registry &, const Context &, int, int) { return Support::Yes(); },
      [&](const sdk::Registry &, const Context &, int, int) {
        return std::make_unique<Kernel<First>>(primary);
      });
  add<First>(extended, "preferred", preferred, cpu);
  extended.set_default<First>("primary");
  extended.add_domain<First>(
      {"alternate", First::hash,
       [&](const Context &, int x, int) {
         return x == alternate.unsupported ? Support::No("no domain") : Support::Yes();
       },
       [&](const Context &, int, int) { return std::make_unique<Kernel<First>>(alternate); }, cpu});
  extended.install_immediate_preference<First>(cpu, {"preferred"}, [](int, int) { return true; });
  extended.freeze();
  extended.invoke<First>(ctx, 3, 1);
  require(primary.runs == 1 && !preferred.runs, "preference replaced an active composition");
  extended.invoke<First>(ctx, 4, 1);
  require(preferred.runs == 1 && !alternate.runs, "domain extension lost preference");
  preferred.unsupported = 4;
  extended.invoke<First>(ctx, 4, 1);
  require(alternate.runs == 1, "preference hid a domain extension");
  preferred.unsupported = 0;
  alternate.unsupported = 4;
  rejects<std::invalid_argument>([&] { extended.invoke<First>(ctx, 4, 1); }, "provider declined");
  require(preferred.runs == 1, "preference widened the domain");

  // A measured preference may coexist with online competition. A miss must
  // give the online resolver a chance, without retrying a completed call.
  sdk::Registry shared;
  Calls baseline, measured, challenger;
  add<First>(shared, "base", baseline, cpu);
  add<First>(shared, "measured", measured, cpu);
  shared.set_default<First>("base");
  shared.add_challenger<First>(
      {"online", First::hash, [](const Context &, int, int) { return Support::Yes(); },
       [&](const Context &, int, int) { return std::make_unique<Kernel<First>>(challenger); }, cpu},
      [](const sdk::Registry &r, const Context &context, const int &a, const int &v,
         const std::vector<std::string> &ids) {
        if (v == 3) return false;
        r.invoke<First>(context, a, v, {ids.at(0)});
        return true;
      });
  shared.install_immediate_preference<First>(cpu, {"measured"}, [](int, int v) { return v == 1; });
  shared.freeze();
  shared.invoke<First>(ctx, 4, 1);
  shared.invoke<First>(ctx, 4, 2);
  shared.invoke<First>(ctx, 4, 3);
  require(measured.runs == 1 && challenger.runs == 1 && baseline.runs == 1,
          "preference, online selection and default did not run in order");
}

void test_binding_limit() {
  struct Binding : First {
    static Shape metadata(int) { return {1}; } // equal geometry, different addresses
  };
  const Context ctx(Device(Device::Type::kCpu, 0));
  sdk::Registry registry;
  Calls baseline, aligned;
  add<Binding>(registry, "base", baseline);
  registry.add_binding_limited<Binding>({
      "aligned", Binding::hash,
      [](const Context &, int x, int) {
        return x % 32 ? Support::No("unaligned") : Support::Yes();
      },
      [&](const Context &, int, int) {
        ++aligned.prepares;
        return std::make_unique<Kernel<Binding>>(aligned);
      }});
  registry.set_default<Binding>("base");
  registry.install_selector<Binding>(ctx.device.type(),
      [](const sdk::Registry &r, const Context &c, int x, int a,
         sdk::Use use, std::optional<bool> projection) {
        if (x == 35) // Unwrapped provider Plan prepared against another address.
          return std::make_optional(r.prepare_fixed<Binding>(c, 32, a, {"aligned"}));
        auto pref = r.resolve_preference<Binding>(c, {"aligned"});
        // Same metadata as 34, but a different binding domain.
        return r.try_prepare_preferred<Binding>(c, x == 34 ? 32 : x, a, [&](auto &) { return &pref; },
                                               use == sdk::Use::Immediate || projection.has_value());
      });
  registry.freeze();
  auto retained = registry.prepare<Binding>(ctx, 32, 0);
  require(retained.provider_id() == "base" && aligned.prepares == 0,
          "retained selection narrowed rebindings");
  retained.run(ctx, 34);
  for (int address : {34, 35}) {
    rejects<std::invalid_argument>([&] {
      registry.prepare_for<Binding>(ctx, address, 0, sdk::Use::Immediate);
    }, "selector returned an unsupported binding");
  }
  auto immediate = registry.prepare_for<Binding>(ctx, 32, 0, sdk::Use::Immediate);
  require(immediate.provider_id() == "aligned", "immediate candidate lost");
  auto projection = registry.try_automatic<Binding>(ctx, 32, 0, sdk::Use::Retained, false);
  require(projection && projection->run_if_supported(ctx, 32, 0) &&
              !projection->run_if_supported(ctx, 34, 0) && aligned.runs == 1,
          "projection cannot return to its retained baseline");
  const tuning::Scope scope{"example", tuning::ExecutionMode::Eager, 0};
  tuning::SelectionSnapshot::Builder builder(registry, scope);
  builder.add_qualified<Binding>(ctx.device, {1}, 0, {"aligned"});
  auto table = std::move(builder).finish();
  require(table->prepare<Binding>(registry, scope, ctx, 32, 0).provider_id() == "base",
          "snapshot narrowed rebindings");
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
  // Replacement checks both pinned registrations, ordinary Plan only its own.
  require(baseline.supports == baseline_supports + 10 &&
              candidate.supports == candidate_supports + 5 &&
              baseline.prepares + candidate.prepares == prepares,
          "executing a prepared plan reentered selection");
}
} // namespace

int main() {
  try {
    require(selection::valid_id("aten.infini.example@1:Tensor.out"),
            "generated provider ID rejected by tuning");
    require(!selection::valid_id("invalid/id") && !selection::valid_id("bad id") &&
                !selection::valid_id("") && !selection::valid_id(std::string(257, 'x')),
            "invalid provider ID admitted by tuning");
    test_target_admission();
    test_session();
    test_selector_boundary();
    test_binding_limit();
    test_immediate_preferences();
    test_selection();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
