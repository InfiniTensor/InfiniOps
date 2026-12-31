#include <infini/ops/provider_sdk.h>
#include <infini/ops/source_provider.h>
#include <iostream>
#include <stdexcept>

using namespace infini::ops;
namespace {
struct Contract {
  static constexpr const char *key = "test.device-default@1";
  static constexpr const char *hash = "test-device-default-hash";
  using Args = int;
  using Metadata = int;
  struct Attrs {
    bool operator==(const Attrs &) const { return true; }
  };
  static int metadata(int args) { return args; }
  static Support validate(const Context &, int, const Attrs &, bool) {
    return Support::Yes();
  }
};
struct Other : Contract {
  static constexpr const char *key = "test.other@1";
  static constexpr const char *hash = "test-other-hash";
};
template <class C> struct Kernel final : sdk::Kernel<C> {
  void execute(const Context &, const typename C::Args &,
               const typename C::Attrs &) override {}
};
template <class C = Contract>
sdk::Provider<C> provider(std::string id,
                          std::optional<Device::Type> device = {},
                          bool supported = true) {
  return {std::move(id), C::hash,
          [supported](const Context &, const auto &, const auto &) {
            return supported ? Support::Yes() : Support::No("provider rejects");
          },
          [](const Context &, const auto &, const auto &) {
            return std::make_unique<Kernel<C>>();
          },
          device};
}
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("expected rejection");
}
// A narrower leaf keeps the same registration role, including when enrolled
// as an online challenger. Only an immediate call may prefer this binding.
struct LimitedLeaf final : sdk::Implementation<Contract>, sdk::source::BindingLimited {
  void execute(const Context &, const Args &, const Attrs &) override {}
};
void check_limited_leaf(const Context &cpu) {
  for (bool online : {false, true}) {
    const auto type = cpu.device.type();
    sdk::Registry reg;
    reg.add(provider("base", type));
    auto candidate = sdk::source::make_provider<LimitedLeaf>("limited");
    if (online) {
      candidate.device = type;
      reg.add_challenger<Contract>(std::move(candidate),
          [](const sdk::Registry &r, const Context &ctx, const int &args,
             const Contract::Attrs &attrs, const std::vector<std::string> &ids) {
            return ids.size() == 1 && r.can_replace<Contract>(ctx, args, attrs, {ids[0]}, true);
          });
    } else {
      sdk::source::install(reg, std::move(candidate), Contract::key, Contract::hash, type, false);
    }
    reg.freeze();
    const Policy policy{"limited"};
    auto pref = reg.resolve_preference<Contract>(cpu, policy);
    auto choose = [&](const auto &) { return &pref; };
    require(!reg.can_replace<Contract>(cpu, 1, {}, policy), "limited leaf allowed for retention");
    require(reg.prepare_preferred<Contract>(cpu, 1, {}, choose).provider_id() == "base",
            "limited leaf replaced retained default");
    auto now = reg.try_prepare_preferred<Contract>(cpu, 1, {}, choose, true);
    require(now && now->provider_id() == "limited", "limited leaf missed immediate request");
    require(reg.invoke_online<Contract>(cpu, 1, {}, {}) == online, "limited challenger role");
    require(!reg.invoke_online<Contract>(cpu, 1, {}, policy), "challenger intercepted pinned call");
  }
}

void check_domain_defaults() {
  const auto type = Device::Type::kCpu;
  const Context cpu{Device(type)};
  constexpr auto standalone = sdk::DomainRole::Standalone;
  sdk::Registry sole;
  sole.add_domain(provider("strided", type), standalone);
  sole.add_variant(provider("tuned", type));
  sole.freeze();
  require(sole.has_default(Contract::key, type) && sole.has_domain_default(Contract::key, type) &&
          sole.prepare<Contract>(cpu, 0, {}).provider_id() == "strided" &&
          !sole.has_default(Contract::key, Device::Type::kNvidia),
          "standalone domain was not scoped to the registered device");

  sdk::Registry restricted;
  restricted.add_domain(provider("strided", type, false), standalone);
  restricted.freeze();
  require(!restricted.can_prepare<Contract>(cpu, 0, {}), "inference widened the support domain");
  rejects([&] { restricted.prepare<Contract>(cpu, 0, {}); });

  sdk::Registry extension;
  extension.add_domain(provider("extension", type));
  extension.freeze();
  require(!extension.has_default(Contract::key, type) &&
          extension.prepare<Contract>(cpu, 0, {}, {"extension"}).provider_id() == "extension",
          "an extension without a primary must not acquire a default");

  sdk::Registry ambiguous;
  ambiguous.add_domain(provider("first", type), standalone);
  ambiguous.add_domain(provider("second", type), standalone);
  ambiguous.freeze();
  require(!ambiguous.has_default(Contract::key, type), "ambiguous domains picked by registration order");

  sdk::Registry excluded;
  excluded.add_domain(provider("optional", type), standalone);
  excluded.freeze_with_candidates({"optional"});
  require(!excluded.has_default(Contract::key, type), "alternative became a product default");

  struct Profile : sdk::detail::RegistryProfile {
    bool requires_explicit_default(std::string_view) const override { return true; }
  };
  sdk::Registry profile;
  profile.install_profile(std::make_unique<Profile>());
  profile.add_domain(provider("strided", type), standalone);
  profile.freeze();
  require(!profile.has_default(Contract::key, type), "standalone domain escaped the profile");

  sdk::Registry global;
  global.add_domain(provider("strided", type), standalone);
  global.add(provider("all"));
  global.freeze();
  require(global.default_id<Contract>(type) == "all" && !global.has_domain_default(Contract::key, type), "domain shadowed an agnostic primary");

  sdk::Registry mixed;
  mixed.add_domain(provider("strided", type), standalone);
  mixed.add_domain(provider("later", type));
  mixed.add_primary(provider("dense", type, false));
  mixed.freeze();
  require(mixed.default_id<Contract>(type) == "dense" &&
          mixed.prepare<Contract>(cpu, 0, {}).provider_id() == "strided" &&
          !mixed.can_prepare<Contract>(cpu, 0, {}, {"dense"}),
          "domain default changed priority or substituted a pinned provider");
  std::string id;
  require(mixed.can_prepare_with_id<Contract>(cpu, 0, {}, {}, id) && id == "strided",
          "preflight lost a domain extension");
  require(!mixed.can_prepare_with_id<Contract>(cpu, 0, {}, {"dense"}, id) && id.empty(),
          "preflight substituted an unsupported pinned provider");
  require(global.can_prepare_with_id<Contract>(cpu, 0, {}, {}, id) && id == "all",
          "preflight changed the default");
  require(!global.can_prepare_with_id<Contract>(cpu, 0, {}, {"missing"}, id) && id.empty(),
          "preflight retained a stale ID");
  require(global.can_prepare_with_id<Contract>(cpu, 0, {}, {"strided"}, id) && id == "strided",
          "preflight ignored a pinned extension");
  rejects([&] { mixed.prepare<Contract>(cpu, 0, {}, {"dense"}); });
  rejects([&] { mixed.prepare_fixed<Contract>(cpu, 0, {}); });
}

// Simulated images on two devices of the same RT type. Candidate discovery
// happens once per preparation, never inside the prepared execution loop.
void check_device_images() {
  const auto type = Device::Type::kNvidia;
  sdk::Registry registry;
  int prepares = 0;
  for (int image = 0; image < 2; ++image) {
    auto p = provider("image" + std::to_string(image), type);
    p.supports = [image](const Context &ctx, int, const Contract::Attrs &) {
      return ctx.device.index() == image ? Support::Yes() : Support::No("no target image");
    };
    p.prepare = [&](const Context &, int, const Contract::Attrs &) {
      ++prepares;
      return std::make_unique<Kernel<Contract>>();
    };
    registry.add(std::move(p));
  }
  registry.freeze();
  Context a(Device(type, 0)), b(Device(type, 1));
  std::string id;
  require(registry.can_prepare_with_id<Contract>(a, 3, {}, {"image0"}, id) && id == "image0" &&
          !registry.can_prepare_with_id<Contract>(b, 3, {}, {"image0"}, id) && id.empty() && !prepares,
          "preflight constructed a kernel or ignored the device index");
  auto pa = registry.prepare<Contract>(a, 3, {}, {"image0"});
  auto pb = registry.prepare<Contract>(b, 3, {}, {"image1"});
  rejects([&] { registry.prepare<Contract>(b, 3, {}, {"image0"}); });
  rejects([&] { pa.run(b, 3); });
  for (int i = 0; i < 32; ++i) {
    pb.run(b, 3);
    pa.run(a, 3);
  }
  require(prepares == 2 && pa.provider_id() == "image0" && pb.provider_id() == "image1",
          "device image selection changed after prepare");
}
// Host protocol only. Stream tokens are never dereferenced by a device runtime.
void check_cache_generation(const Context &cpu) {
  static std::function<void()> nested;
  struct CountingKernel final : sdk::Kernel<Contract> {
    explicit CountingKernel(int &count) : live(count) { ++live; }
    ~CountingKernel() override { --live; }
    void execute(const Context &ctx, const int &shape, const Contract::Attrs &) override {
      if (nested) std::exchange(nested, {})();
      *static_cast<int *>(ctx.stream) = shape;
    }
    int &live;
  };
  static int live = 0; // the final cached instance is destroyed at thread exit
  sdk::Registry registry;
  auto counted = provider("counted");
  counted.prepare = [](const Context &, int, const Contract::Attrs &) {
    return std::make_unique<CountingKernel>(live);
  };
  registry.add(std::move(counted));
  registry.freeze();
  int streams[2] = {-1, -1};
  int prepared = 0;
  static std::size_t epoch = 0;
  struct Domain {
    static std::size_t cache_epoch() { return epoch; }
  };
  const auto run = [&](int shape, int stream) {
    auto ctx = cpu;
    ctx.stream = &streams[stream];
    auto prepare = [&] {
      ++prepared;
      return registry.prepare<Contract>(ctx, shape, {});
    };
    sdk::cached_call<Contract, int, decltype(prepare), sdk::PlanCacheHasher<int, int>,
                     sdk::StrictPlanSubmit, Domain>(registry, ctx, shape, 0, std::move(prepare));
    require(streams[stream] == shape, "cached plan ignored the submission stream");
  };
  int confirmations = 0;
  bool drained = false;
  sdk::ScopedPlanCacheRetirement budget(registry, 16, [&](std::string_view key) {
    require(key == Contract::key, "wrong cache site");
    ++confirmations;
    return drained;
  });
  for (int shape = 0; shape < 18; ++shape)
    run(shape, 0);
  require(confirmations == 2 && live == 18, "retired an unconfirmed plan or rejected a miss");
  run(0, 1);
  require(confirmations == 2 && prepared == 18, "a cache hit requested a drain");
  drained = true;
  for (int shape = 18; shape < 4096; ++shape)
    run(shape, 0);
  run(4095, 1);
  require(prepared == 4096 && live > 0 && live <= 16,
          "unexpected preparation or shape retention");
  registry.clear_plan_cache();
  run(1, 1);
  require(live == 1 && prepared == 4097, "obsolete cache generation survived the next call");
  {
    int drains = 0;
    sdk::ScopedPlanCacheRetirement small(registry, 1, [&](auto) {
      ++drains;
      run(3, 0); // No recursive retirement while checking completion.
      return true;
    });
    nested = [&] {
      run(2, 0);
      require(live == 2 && drains == 1, "retired the active plan or recursively drained");
    };
    run(1, 1);
    run(1, 0);
    require(drains == 1, "active plan was not retained");
    run(4, 0);
    require(live == 1 && drains == 2, "idle plans survived confirmed retirement");
  }
  for (int i = 0; i < 32; ++i) {
    ++epoch;
    const auto before = prepared;
    run(4, 0);
    run(4, 0);
    require(prepared == before + 1 && live == 1, "cache domain failed to retire stale plans");
  }
}
void check_retired_registries(const Context &cpu) {
  struct Bound final : sdk::Kernel<Contract> {
    int &live;
    explicit Bound(int &count) : live(count) { ++live; }
    ~Bound() override { --live; }
    Support binding_support(const Context &ctx) const override {
      return ctx.stream ? Support::No("foreign stream") : Support::Yes();
    }
    void execute(const Context &, const int &, const Contract::Attrs &) override {}
  };
  static int live = 0;
  for (int i = 0; i < 256; ++i) {
    sdk::Registry registry;
    auto p = provider("bound");
    p.prepare = [](const Context &, int, const Contract::Attrs &) {
      return std::make_unique<Bound>(live);
    };
    registry.add(std::move(p));
    registry.freeze();
    sdk::cached_call<Contract>(registry, cpu, 7, 0, [&] {
      return registry.prepare<Contract>(cpu, 7, {});
    });
    require(live == 1, "explicitly drained registry retained a kernel");
    auto plan = registry.prepare<Contract>(cpu, 7, {});
    auto foreign = cpu;
    foreign.stream = &live;
    rejects([&]{ plan.validate_execution(foreign, 7); });
    require(!plan.run_if_supported(foreign, 7, {}), "foreign stream admitted");
    plan.run(cpu, 7);
    registry.clear_plan_cache();
  }
}
} // namespace
int main() {
  try {
    const Context cpu{Device{Device::Type::kCpu}}, gpu{Device{Device::Type::kNvidia}},
        other{Device{Device::Type::kMoore}};
    check_limited_leaf(cpu);
    check_domain_defaults();
    check_device_images();
    check_cache_generation(cpu);
    check_retired_registries(cpu);
    const Contract::Attrs attrs{};
    sdk::Registry registry;
    registry.add(provider("cpu", Device::Type::kCpu));
    registry.add(provider("gpu", Device::Type::kNvidia));
    registry.add(provider("fallback"));
    registry.add(provider("bad", Device::Type::kCpu, false));
    registry.add(provider<Other>("foreign"));
    rejects(
        [&] { registry.set_default<Contract>(Device::Type::kCpu, "missing"); });
    rejects(
        [&] { registry.set_default<Contract>(Device::Type::kCpu, "foreign"); });
    registry.set_default<Contract>("fallback");
    rejects(
        [&] { registry.set_default<Contract>(Device::Type::kNvidia, "cpu"); });
    registry.set_default<Contract>(Device::Type::kCpu, "cpu");
    registry.set_default<Contract>(Device::Type::kNvidia, "gpu");
    rejects([&] { registry.set_default<Contract>(Device::Type::kCpu, "bad"); });
    registry.freeze();
    require(registry.prepare<Contract>(cpu, 0, attrs).provider_id() == "cpu",
            "CPU default ignored");
    require(registry.prepare<Contract>(gpu, 0, attrs).provider_id() == "gpu",
            "GPU default ignored");
    require(registry.prepare<Contract>(other, 0, attrs).provider_id() ==
                "fallback",
            "contract fallback changed");
    require(registry.prepare<Contract>(cpu, 0, attrs, Policy{"fallback"})
                    .provider_id() == "fallback",
            "explicit policy lost precedence");
    rejects([&] { registry.prepare<Contract>(cpu, 0, attrs, Policy{"gpu"}); });
    require(!registry.can_prepare<Contract>(cpu, 0, attrs, Policy{"gpu"}),
            "wrong-device provider was admitted through explicit policy");
    rejects([&] { registry.prepare<Contract>(cpu, 0, attrs, Policy{"bad"}); });
    rejects([&] {
      registry.set_default<Contract>(Device::Type::kMoore, "fallback");
    });
    require(registry.provider_ids<Contract>(Device::Type::kCpu) ==
                std::vector<std::string>{"bad", "cpu", "fallback"},
            "CPU suite silently filtered a rejecting declared provider");
    require(registry.provider_ids<Contract>(Device::Type::kNvidia) ==
                std::vector<std::string>{"fallback", "gpu"},
            "GPU enumeration mixed declared devices");
    require(registry.provider_ids<Contract>().size() == 4,
            "unfiltered enumeration changed");
    sdk::Registry explicit_only;
    explicit_only.add(provider("cpu", Device::Type::kCpu));
    explicit_only.add(provider("gpu", Device::Type::kNvidia));
    explicit_only.set_default<Contract>(Device::Type::kCpu, "cpu");
    explicit_only.freeze();
    require(explicit_only.prepare<Contract>(cpu, 0, attrs).provider_id() ==
                "cpu",
            "partial explicit default failed");
    require(explicit_only.prepare<Contract>(gpu, 0, attrs).provider_id() == "gpu",
            "CPU override suppressed the unique GPU default");
    require(explicit_only.prepare<Contract>(gpu, 0, attrs, Policy{"gpu"})
                    .provider_id() == "gpu",
            "explicit nondefault GPU provider failed");
    sdk::Registry scoped_global;
    scoped_global.add(provider("cpu", Device::Type::kCpu));
    scoped_global.add(provider("gpu", Device::Type::kNvidia));
    scoped_global.add(provider("cpu-alternative", Device::Type::kCpu));
    scoped_global.set_default<Contract>("cpu");
    scoped_global.freeze();
    require(scoped_global.prepare<Contract>(cpu, 0, attrs).provider_id() == "cpu" &&
                scoped_global.prepare<Contract>(gpu, 0, attrs).provider_id() == "gpu" &&
                !scoped_global.can_prepare<Contract>(other, 0, attrs),
            "global default escaped its declared device");
    sdk::Registry separate_devices;
    separate_devices.add(provider("cpu", Device::Type::kCpu));
    separate_devices.add(provider("gpu", Device::Type::kNvidia));
    separate_devices.freeze();
    require(separate_devices.prepare<Contract>(cpu, 0, attrs).provider_id() == "cpu" &&
                separate_devices.prepare<Contract>(gpu, 0, attrs).provider_id() == "gpu",
            "unique providers on distinct devices need independent defaults");
    auto prepared = separate_devices.prepare<Contract>(gpu, 0, attrs);
    const Context another_gpu(Device(Device::Type::kNvidia, 1));
    rejects([&] { prepared.run(cpu, 0); });
    rejects([&] { prepared.run(another_gpu, 0); });
    auto rebound = gpu;
    rebound.stream = &prepared;
    prepared.run(rebound, 0);
    sdk::Registry device_ambiguity;
    device_ambiguity.add(provider("cpu", Device::Type::kCpu));
    device_ambiguity.add(provider("gpu", Device::Type::kNvidia));
    device_ambiguity.add(provider("gpu-alternative", Device::Type::kNvidia));
    device_ambiguity.freeze();
    require(device_ambiguity.prepare<Contract>(cpu, 0, attrs).provider_id() == "cpu" &&
                !device_ambiguity.can_prepare<Contract>(gpu, 0, attrs) &&
                device_ambiguity.prepare<Contract>(gpu, 0, attrs, Policy{"gpu"})
                        .provider_id() == "gpu",
            "GPU ambiguity affected CPU selection or explicit GPU policy");
    sdk::Registry supplemental;
    supplemental.add(provider("portable"));
    const auto type = cpu.device.type();
    auto install = [&](auto p, bool primary = false) {
      sdk::source::install(supplemental, std::move(p), Contract::key,
                           Contract::hash, type, primary);
    };
    rejects([&] { install(provider("shadow"), true); });
    rejects([&] { install(provider("wrong_device", Device::Type::kNvidia)); });
    rejects([&] { install(provider<Other>("wrong_key")); });
    install(provider("alternative"));
    install(provider("unsupported", type, false));
    sdk::source::install(supplemental, provider<Other>("only"),
                         Other::key, Other::hash, type, false);
    supplemental.freeze();
    sdk::Registry across;
    across.add_primary(provider("primary.cpu", Device::Type::kCpu));
    across.set_default<Contract>("primary.cpu");
    across.add_primary(provider("primary.gpu", Device::Type::kNvidia));
    rejects([&] { across.add_primary(provider("duplicate", Device::Type::kCpu)); });
    across.freeze();
    require(across.prepare<Contract>(cpu, 0, attrs).provider_id() == "primary.cpu" &&
                across.prepare<Contract>(gpu, 0, attrs).provider_id() == "primary.gpu",
            "source defaults must be isolated by device");
    require(supplemental.prepare<Contract>(cpu, 0, attrs).provider_id() == "portable" &&
                supplemental.prepare<Contract>(cpu, 0, attrs, Policy{"alternative"}).provider_id() ==
                    "alternative" && !supplemental.has_default(Other::key, type) &&
                !supplemental.can_prepare<Other>(cpu, 0, attrs) &&
                supplemental.can_prepare<Other>(cpu, 0, attrs, Policy{"only"}),
            "source variant changed default selection");
    rejects([&] { supplemental.prepare<Contract>(cpu, 0, attrs, Policy{"unsupported"}); });
    sdk::Registry ambiguous;
    ambiguous.add(provider("one"));
    ambiguous.add(provider("two"));
    rejects([&] { ambiguous.freeze(); });
    sdk::Registry old_unique;
    old_unique.add(provider("single"));
    old_unique.freeze();
    require(old_unique.prepare<Contract>(cpu, 0, attrs).provider_id() ==
                "single",
            "old sole-provider default changed");
    std::cout << "PASS explicit device defaults, precedence, frozen policies, "
                 "ambiguity and device suite enumeration\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
