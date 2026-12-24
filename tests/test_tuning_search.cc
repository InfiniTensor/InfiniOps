#include "../tools/tuning/reuse.h"
#include <infini/ops/experimental/session.h>
#include <infini/ops/experimental/prepared_choice.h>
#include "add_key.h"

#undef INFINIOPS_REGISTER_PACKAGE
#define INFINIOPS_REGISTER_PACKAGE(callback)
#include "../providers/cpu/native/add_v2/add_v2.cc"

#include <iostream>
#include <sstream>

using namespace infini::ops;
using namespace experimental::tuning;
using namespace offline;
using Op = contracts::Add;

namespace {
void check_at(bool ok, int line) {
  if (!ok)
    throw std::runtime_error("tuning regression, line " + std::to_string(line));
}
#define check(...) check_at((__VA_ARGS__), __LINE__)
template <class F> void rejects(F fn) {
  try {
    fn();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("expected rejection");
}

struct LastFirst {
  std::optional<std::string> ask(const std::vector<std::string> &ids,
                                 const std::vector<Observation> &, std::size_t) const {
    return ids.back();
  }
};

struct FakeClock {
  static inline int ticks = 0;
  static std::chrono::milliseconds now() { return std::chrono::milliseconds(ticks); }
};
struct FakeWindow {
  bool fail;
  void submit() { ++FakeClock::ticks; }
  void complete() {
    FakeClock::ticks += 9;
    if (fail)
      throw std::invalid_argument("fence failed");
  }
  void verify() { FakeClock::ticks += 50; }
};

void protocol() {
  auto make = [](const std::string &id, Phase) {
    FakeClock::ticks += 100;
    return FakeWindow{id == "error"};
  };
  check(measure<FakeClock>(make, "ok", Phase::Search) == 0.01);
  rejects([&] { measure<FakeClock>(make, "error", Phase::Search); });
  auto timed = [](const std::string &id, Phase phase) {
    if (id == "base") return 10.;
    if (id == "a") return phase == Phase::Search ? 5. : 11.;
    return 8.;
  };
  auto accept = [](const auto &, const auto &pairs) { return pairs.front().ratio() < 1.; };
  auto result = search("base", {"a","b"}, 2, 1, Enumerate{}, timed, accept);
  check(!result.winner && result.trials.size() == 2 && result.holdout.size() == 1);
  check(search("base", {"a","b"}, 1, 1, LastFirst{}, timed, accept).winner == "b");
  rejects([&] { search("base", {"a","a"}, 2, 1, Enumerate{}, timed, accept); });
}

// A second implementation for this CPU test only. Installation does not
// change the product registry, the Add contract or its numerical policy.
int builds = 0, drains = 0;
bool fail_after_write = false;
bool reject_binding = false;
struct Dense final : sdk::Kernel<Op> {
  Support binding_support(const Context &) const override {
    return reject_binding ? Support::No("test binding expired") : Support::Yes();
  }
  void execute(const Context &, const Op::Args &a, const Op::Attrs &attrs) override {
    const auto *x = static_cast<const float *>(a.input.data());
    const auto *y = static_cast<const float *>(a.other.data());
    auto out = a.out;
    auto *z = static_cast<float *>(out.data());
    for (std::size_t i = 0; i < out.numel(); ++i)
      z[i] = x[i] + float(attrs.alpha) * y[i];
    if (fail_after_write) throw std::runtime_error("after submission");
  }
};

constexpr auto variant = "test.cpu.add.dense";
void assemble(sdk::Registry &reg, sdk::Registry::Selector<Op> chooser = {}) {
  if (chooser) reg.install_selector<Op>(Device::Type::kCpu, std::move(chooser));
  register_add(reg);
  reg.add<Op>({variant, Op::hash,
      [](const Context &ctx, const Op::Args &a, const auto &) {
        if (ctx.device.index() != 0 || ctx.stream || a.out.dtype() != DataType::kFloat32 ||
            a.out.ndim() != 1)
          return Support::No("requires CPU 0 FP32 vectors on the default stream");
        for (const auto *v : {&a.input, &a.other, &a.out})
          if (v->ndim() != 1 || v->size(0) != a.out.size(0) || v->stride(0) != 1)
            return Support::No("requires equal dense vectors");
        return Support::Yes();
      },
      [](const auto &, const auto &, const auto &) { ++builds; return std::make_unique<Dense>(); },
      Device::Type::kCpu});
  reg.freeze_with_candidates({variant});
}

void noop(const Context &) noexcept {}

struct Window {
  std::optional<sdk::Plan<Op>> retained;
  const sdk::Registry &registry;
  const SelectionSession &session;
  Policy policy;
  Phase phase;
  const Context &ctx;
  const Op::Args &args;
  const Op::Attrs &attrs;
  std::vector<float> &out;
  std::size_t calls;
  sdk::Plan<Op> prepare() const {
    if (phase == Phase::Search)
      return registry.prepare<Op>(ctx, args, attrs, policy);
    return session.prepare<Op>(ctx, args, attrs);
  }
  void submit() {
    for (std::size_t i = 0; i < calls; ++i) {
      if (retained)
        retained->call(ctx, args);
      else
        prepare().call(ctx, args);
    }
  }
  void complete() {} // synchronous CPU
  void verify() {
    for (float value : out)
      check(value == 7.f);
  }
};

void roundtrip(Lifetime lifetime, bool overhead) {
  sdk::Registry registry;
  assemble(registry);
  const Context ctx(Device(Device::Type::kCpu, 0));
  const DeviceTarget target{ctx.device, "test", "host", "local", 1, {}};
  const MeasurementProfile profile{lifetime, Objective::Latency, overhead ? 2048u : 16u, 1};
  const auto scope = profile.scope(target, "development", ExecutionMode::Eager, 0);
  std::vector<float> x(4096, 1.f), y(4096, 3.f), out(4096);
  auto view = [&](auto &v) { return Tensor(v.data(), {v.size()}, DataType::kFloat32, ctx.device); };
  const Op::Args args{view(x), view(y), view(out)};
  const Op::Attrs attrs{2.};
  const auto metadata = Op::metadata(args);
  const auto key = workload_key(ctx.device, metadata, attrs);
  const auto hint = [&](const auto &device, std::string family, std::string input,
                        std::size_t scratch = 0) {
    return suggestion_key(device, profile, "development", family, ExecutionMode::Eager, scratch, input);
  };
  auto other = target;
  other.physical_id = "second";
  ++other.context_generation;
  const auto group = hint(target, "class", key);
  check(profile.scope(other, "development", ExecutionMode::Eager, 0).environment != scope.environment);
  check(hint(other, "class", key) == group);
  check(hint(other, "class", key, 4) != group);
  check(hint(other, "different", key) != group);
  check(hint(other, "class", workload_key(ctx.device, metadata, {1.})) != group);
  other.runtime += "-changed";
  check(hint(other, "class", key) != group);
  other = target;
  other.features.insert("different");
  check(hint(other, "class", key) != group);
  rejects([&] { hint(target, "", key); });
  std::vector<std::string> ids{"a","b"};
  check(!apply_suggestion({{group,"stale"}}, group, ids) && ids.size()==2);
  check(apply_suggestion({{group,"b"}}, group, ids) && ids==std::vector<std::string>{"b"});
  // The original winner loses on this device. Nothing is published.
  auto trial = search("base", ids, 1, 1, Enumerate{}, [](auto &id, Phase) {
    return id == "base" ? 1.0 : 2.0;
  }, [](const auto &, const auto &) { return true; });
  check(!trial.winner && trial.trials.size()==1);
  check(workload_key(ctx.device, metadata, {0.}) != workload_key(ctx.device, metadata, {-0.}));
  const QualifiedImage image{variant, ctx.device.type(), target.runtime, target.architecture,
                             {}, 0, false};
  auto admit = [&](auto &builder, const auto &reg) {
    return bool(builder.template add_for_target<Op>(
        reg, profile.deployment_id("development"), target, ctx, args, attrs, {image}));
  };
  SelectionSnapshot::Builder builder(registry, scope);
  check(admit(builder, registry));
  SnapshotPublication pub(registry, scope);
  check(pub.publish(0, {1, std::move(builder).finish()}));
  SelectionSession fixed(registry, scope, noop), automatic(registry, scope, noop, &pub);
  const std::string base = fixed.prepare<Op>(ctx, args, attrs).provider_id();
  if (!overhead) {
    using Choice = PreparedChoice<Op>;
    const Scope window{"unit", ExecutionMode::Eager, 0};
    {
      sdk::Registry unified;
      int visited = 0;
      assemble(unified, [&](const sdk::Registry &r, const Context &context, const Op::Args &live,
                            const Op::Attrs &values, sdk::Use use, std::optional<bool> graph)
                            -> std::optional<sdk::Plan<Op>> {
        ++visited;
        if (use != sdk::Use::Cached || graph.value_or(false)) return std::nullopt;
        auto lease = std::make_unique<Choice>();
        const auto hit = lease->bind(r, context, live, values, window, variant, true);
        if (hit == Choice::Result::Miss) return std::nullopt;
        return Choice::release(std::move(lease), context);
      });
      const auto start = builds;
      {
        auto modern = unified.prepare_for<Op>(ctx, args, attrs, sdk::Use::Cached);
        check(modern.provider_id() == variant);
        reject_binding = true;
        check(!modern.run_if_supported(ctx, args, attrs));
        reject_binding = false;
        modern.call(ctx, args);
        auto simultaneous = unified.try_automatic<Op>(ctx, args, attrs, sdk::Use::Cached, false);
        check(simultaneous && simultaneous->provider_id() == variant && builds == start + 2);
      }
      auto projected = unified.try_automatic<Op>(ctx, args, attrs, sdk::Use::Cached, false);
      check(projected && projected->run_if_supported(ctx, args, attrs));
      check(!projected->run_if_supported(ctx, args, Op::Attrs{9.}));
      check(builds == start + 2);
      check(!unified.try_automatic<Op>(ctx, args, attrs, sdk::Use::Cached, true));
      check(unified.prepare<Op>(ctx, args, attrs).provider_id() == base);
      check(unified.prepare_for<Op>(ctx, args, attrs, sdk::Use::Immediate).provider_id() == base);
      const auto before_explicit = visited;
      check(unified.prepare_for<Op>(ctx, args, attrs, sdk::Use::Cached, Policy{base}).provider_id() == base);
      check(visited == before_explicit);
      unified.clear_plan_cache();
      check(unified.prepare_for<Op>(ctx, args, attrs, sdk::Use::Cached).provider_id() == variant);
      check(builds == start + 3);
      // Reclaim neither a foreign destructor's lease nor a failed submission.
      auto borrowed = unified.prepare_for<Op>(ctx, args, attrs, sdk::Use::Cached);
      check(builds == start + 3);
      std::thread retire([plan = std::move(borrowed)]() mutable {
        auto owned_here = std::move(plan);
      });
      retire.join();
      {
        auto failing = unified.prepare_for<Op>(ctx, args, attrs, sdk::Use::Cached);
        check(builds == start + 4);
        out.front() = 0;
        fail_after_write = true;
        try {
          failing.call(ctx, args);
          check(false);
        } catch (const std::runtime_error &error) {
          check(std::string(error.what()) == "after submission");
        }
        fail_after_write = false;
        check(out.front() == 7.f);
      }
      check(unified.prepare_for<Op>(ctx, args, attrs, sdk::Use::Cached).provider_id() == variant);
      check(builds == start + 5);
    }
    {
      const Op::Args tied{view(x), view(x), view(out)};
      const Op::Args rebound{view(y), view(y), view(out)};
      const auto probe = &key_detail::AliasKey<Op>::get;
      check(workload_key(ctx.device, args, attrs) == key);
      check(workload_key(ctx.device, tied, attrs) != key);
      check(workload_key(ctx.device, tied, attrs) == workload_key(ctx.device, rebound, attrs));
      check(!probe(Op::Args{Tensor(nullptr, {x.size()}, DataType::kFloat32, ctx.device),
                            view(y), view(out)}));
      auto bind = [&](const Op::Args &live, char intent, Choice::Result expected, bool recycle) {
        auto choice = std::make_unique<Choice>();
        check(choice->bind(registry, ctx, live, attrs, window, variant, recycle,
                           intent, probe(live).value()) == expected);
        return Choice::release(std::move(choice), ctx);
      };
      for (bool recycle : {false, true}) {
        auto selected = bind(tied, 'c', Choice::Result::Prepared, recycle);
        // Input/input aliasing may change on a live Plan when both
        // implementations support it. The next Prepare still uses a new key.
        selected.validate_execution(ctx, args);
        check(selected.run_if_supported(ctx, args, attrs));
        check(selected.run_if_supported(ctx, rebound, attrs));
      }
      bind(args, 'c', Choice::Result::Prepared, true);
      bind(tied, 'm', Choice::Result::Prepared, true);
      bind(rebound, 'c', Choice::Result::Reused, true);
      key_detail::Aliases composite;
      check(composite.add(std::optional<Tensor>{}) &&
            composite.add(std::vector<Tensor>{view(x), view(y)}) &&
            composite.add(std::optional<Tensor>{view(x)}));
      check(!std::move(composite).finish().empty());
      key_detail::Aliases separate;
      check(separate.add(view(x)));
      check(separate.add(Tensor(x.data(), {0}, DataType::kFloat32, ctx.device)));
      check(separate.add(Tensor(x.data(), {8}, DataType::kFloat32, Device(Device::Type::kCpu, 1))));
      check(std::move(separate).finish().empty());
      check(!key_detail::Aliases{}.add(Tensor(x.data(), {8, 2}, DataType::kFloat32,
                                             ctx.device, {1})));
      check(!key_detail::Aliases{}.add(Tensor(x.data(), {8}, DataType::kFloat32,
                                             ctx.device, {std::numeric_limits<std::ptrdiff_t>::max()})));
      std::vector<Tensor> batch;
      for (int i = 0; i < 10; ++i)
        batch.emplace_back(Tensor(x.data() + i, {1}, DataType::kFloat32, ctx.device));
      key_detail::Aliases large;
      check(large.add(batch) && large.add(batch.back()));
      check(!std::move(large).finish().empty());
      auto displacement = [&](int first, int second) {
        key_detail::Aliases pair;
        for (auto offset : {first, second})
          check(pair.add(Tensor(x.data() + offset, {8}, DataType::kFloat32, ctx.device)));
        return std::move(pair).finish();
      };
      check(displacement(0, 8).empty());
      check(displacement(0, 1) == displacement(2, 3));
      check(displacement(0, 1) != displacement(1, 0));
      check(displacement(0, 1) != displacement(0, 2));
    }
    const auto initial_builds = builds;
    {
      Choice live;
      check(live.bind(registry, ctx, args, attrs, window, variant, true) == Choice::Result::Prepared);
      {
        Choice concurrent;
        check(concurrent.bind(registry, ctx, args, attrs, window, variant, true) == Choice::Result::Prepared);
      }
      for (int i = 0; i < 32; ++i) {
        Choice item;
        check(item.bind(registry, ctx, args, attrs, window, variant, true) == Choice::Result::Reused);
        check(item.run(ctx, args, attrs));
      }
      check(builds == initial_builds + 2);
      registry.clear_plan_cache();
      Choice invalidated;
      check(invalidated.bind(registry, ctx, args, attrs, window, variant, true) == Choice::Result::Prepared);
      Choice missing;
      check(missing.bind(registry, ctx, args, attrs, window, "missing", true) == Choice::Result::Miss);
      check(builds == initial_builds + 3);
    }
    {
      auto another = ctx;
      another.stream = reinterpret_cast<void *>(1);
      Choice isolated;
      // CPU streams are null. An invalid stream cannot borrow a valid Plan.
      check(isolated.bind(registry, another, args, attrs, window, variant, true) == Choice::Result::Miss);
      const Scope different_target{"another", ExecutionMode::Eager, 0};
      check(isolated.bind(registry, ctx, args, attrs, different_target, variant, true) == Choice::Result::Prepared);
      Choice excluded;
      check(excluded.bind(registry, ctx, args, attrs, window, variant) == Choice::Result::Prepared);
      check(builds == initial_builds + 5);
    }
    SelectionSession session(registry, scope, [](const Context &) noexcept { ++drains; }, &pub);
    const int before = builds;
    const int retired = drains;
    {
      auto site = session.bind<Op>(ctx, args, attrs);
      check(site.provider_id() == variant);
      std::vector<float> second(x.size());
      for (int i = 0; i < 32; ++i)
        site.call(ctx, {view(x), view(y), view(i % 2 ? second : out)});
      check(builds == before + 1 && second.back() == 7.f && out.front() == 7.f);
      auto wrong = ctx;
      wrong.stream = &out;
      rejects([&] { site.call(wrong, args); });
      std::thread foreign([&] { rejects([&] { site.call(ctx, args); }); });
      foreign.join();
      check(session.bind<Op>(ctx, args, attrs, Policy{base}).provider_id() == base);
      registry.clear_plan_cache();
      rejects([&] { site.call(ctx, args); });
    }
    check(drains == retired + 2);
    auto other_site = session.bind<Op>(ctx, args, attrs);
    std::vector<float> smaller(4);
    rejects([&] { other_site.call(ctx, {view(x),view(y),view(smaller)}); });
    rejects([&] { other_site.call(ctx, args); });
  }
  auto make = [&](const std::string &id, Phase phase) {
    std::fill(out.begin(), out.end(), 0.f);
    Window window{std::nullopt, registry, id == base ? fixed : automatic, {id}, phase,
                  ctx, args, attrs, out, profile.calls};
    auto plan = window.prepare();
    check(plan.provider_id() == id);
    plan.call(ctx, args);
    if (lifetime == Lifetime::Retained)
      window.retained.emplace(std::move(plan));
    window.verify();
    std::fill(out.begin(), out.end(), 0.f);
    return window;
  };
  // Optional diagnostic. Both arms execute exactly the same candidate.
  // Search uses an explicit Registry ID, Confirmation a pinned decision.
  if (overhead) {
    for (int block = 0; block < 7; ++block) {
      std::cout << (lifetime == Lifetime::Retained ? "retained" : "per-call");
      for (auto phase : {Phase::Search, Phase::Confirmation, Phase::Confirmation, Phase::Search})
        std::cout << ' ' << measure(make, variant, phase) * 1e9 / profile.calls;
      std::cout << '\n';
    }
    return;
  }
  auto result = search(base, {variant}, 1, 3, Enumerate{},
      [&](const auto &id, Phase phase) { return measure(make, id, phase); },
      [](const auto &, const auto &blocks) {
        return std::all_of(blocks.begin(), blocks.end(),
                           [](const auto &b) { return b.ratio() < 1.; });
      });
  std::cout << (lifetime == Lifetime::Retained ? "retained" : "per-call")
            << " development only: search ratio=" << result.trials.front().block.ratio();
  for (const auto &block : result.holdout)
    std::cout << " confirmation=" << block.ratio();
  std::cout << " selected=" << result.winner.value_or(base) << '\n';
  // No speed assertion on shared hardware. Always exercise nonempty import.
  sdk::Registry fresh;
  assemble(fresh);
  const auto decode = [&](const std::string &bytes, const Scope &expected) {
    std::istringstream input(bytes);
    return ArtifactCodec::load(input, fresh, expected,
        [&](std::string_view received) { return received == bytes; },
        [&](auto &b, std::string_view workload, const Policy &choice) {
          return workload == key && choice.provider_id == variant && admit(b, fresh);
        });
  };
  const auto fixture = ArtifactCodec::encode(scope, {{key, variant}});
  {
    std::istringstream encoded(fixture);
    const auto parsed = ArtifactCodec::read(encoded, [](auto) { return true; });
    check(parsed.scope == scope && parsed.records.size() == 1 &&
          parsed.records.at(key) == variant);
    rejects([&] {
      std::istringstream denied(fixture);
      ArtifactCodec::read(denied, [](auto) { return false; });
    });
  }
  rejects([&] { decode(fixture + "!", scope); });
  rejects([&] { decode(fixture.substr(0, fixture.size()-1), scope); });
  rejects([&] { decode(ArtifactCodec::encode(scope, {{key, "foreign"}}), scope); });
  rejects([&] { decode(ArtifactCodec::encode(scope, {{key, variant}, {"unknown", variant}}), scope); });
  rejects([&] { decode(fixture, Scope{"other", scope.mode, 0}); });
  check(decode(fixture, scope)->prepare<Op>(fresh, scope, ctx, args, attrs).provider_id() == variant);
  std::vector<ArtifactCodec::Record> records;
  if (result.winner)
    records.push_back({key, *result.winner});
  SnapshotPublication loaded(fresh, scope);
  check(loaded.publish(0, {1, decode(ArtifactCodec::encode(scope, records), scope)}));
  SelectionSession pinned(fresh, scope, noop, &loaded);
  auto plan = pinned.prepare<Op>(ctx, args, attrs);
  check(plan.provider_id() == result.winner.value_or(base));
  std::fill(out.begin(), out.end(), 0.f);
  plan.call(ctx, args);
  for (float value : out)
    check(value == 7.f);
}
} // namespace

int main(int argc, char **argv) {
  bool overhead = argc == 2 && std::string_view(argv[1]) == "--overhead";
  if (argc != 1 && !overhead)
    return 2;
  protocol();
  roundtrip(Lifetime::PerCall, overhead);
  roundtrip(Lifetime::Retained, overhead);
}
