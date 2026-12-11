#include <infini/ops.h>

#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

// Instrumented native stand-ins verify ownership/selection protocol, not math
// or production qualification. Real old/new kernel tests remain independent.
namespace infini::ops::configuration_test {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void invalid(F f, const std::string &part) {
  try {
#if __has_include(<infini/ops/contracts/mul_scalar.h>)
    const auto &registry = sdk::global_registry();
    require(registry.provider_ids<contracts::Mul>(Device::Type::kCpu).empty(),
            "scalar-only provider incorrectly registered a tensor view");
    require(registry.provider_ids<contracts::MulScalar>(Device::Type::kCpu).size() == 1,
            "scalar-only provider lost its canonical view");
#endif
    f();
  } catch (const std::invalid_argument &e) {
    require(std::string(e.what()).find(part) != std::string::npos,
            "wrong rejection");
    return;
  }
  throw std::runtime_error("expected invalid_argument");
}
struct Stats {
  int clones = 0;
  int live = 0;
};
struct TraceConfig : Config {
  std::shared_ptr<Stats> stats = std::make_shared<Stats>();
  int marker = 1;
  bool cloned = false;
  bool throw_clone = false;
  bool null_clone = false;
  bool throw_query = false;
  bool throw_ctor = false;
  ~TraceConfig() override {
    if (cloned)
      --stats->live;
  }
  std::unique_ptr<Config> Clone() const override {
    ++stats->clones;
    if (throw_clone)
      throw std::invalid_argument("config Clone sentinel");
    if (null_clone)
      return {};
    auto result = std::make_unique<TraceConfig>(*this);
    result->cloned = true;
    ++result->marker;
    ++stats->live;
    return result;
  }
};
struct SlotChangingConfig : TraceConfig {
  std::unique_ptr<Config> Clone() const override {
    auto result = TraceConfig::Clone();
    const_cast<SlotChangingConfig *>(this)->set_implementation_index(77);
    return result;
  }
};
// Native composition helpers may derive from Operator without a public
// declaration, Binding or ExecutionFamily. Instantiating their virtual table
// must not manufacture a public contract or instantiate prepared-family APIs.
struct InternalKey : Operator<InternalKey> {
  virtual int marker() const = 0;
};
struct InternalNative final : InternalKey {
  int marker() const override {
    const auto *trace = dynamic_cast<const TraceConfig *>(config_ptr_.get());
    return trace ? trace->marker : -1;
  }
};
template <class T, class = void> struct Complete : std::false_type {};
template <class T>
struct Complete<T, std::void_t<decltype(sizeof(T))>> : std::true_type {};
static_assert(!Complete<compat::ExecutionFamily<InternalKey>>::value,
              "internal helper must remain outside the public catalog");
struct AddNative : Add {
  inline static int preparations = 0;
  inline static std::size_t last_slot = 0;
  int ctor_marker;
  static bool supports(const Config &config, Tensor, Tensor, double, Tensor) {
    const auto *trace = dynamic_cast<const TraceConfig *>(&config);
    if (trace && trace->throw_query)
      throw std::invalid_argument("query sentinel");
    return true;
  }
  AddNative(const Config &config, Tensor a, Tensor b, double alpha, Tensor out)
      : Add(a, b, alpha, out),
        ctor_marker(dynamic_cast<const TraceConfig *>(&config)
                        ? static_cast<const TraceConfig &>(config).marker
                        : 0) {
    ++preparations;
    const auto *trace = dynamic_cast<const TraceConfig *>(&config);
    if (trace && trace->throw_ctor)
      throw std::invalid_argument("constructor sentinel");
  }
  void operator()(Tensor, Tensor, double, Tensor out) const override {
    const auto *trace = dynamic_cast<const TraceConfig *>(config_ptr_.get());
    last_slot = config_ptr_ ? config_ptr_->implementation_index() : 999;
    *static_cast<float *>(out.data()) =
        float(100 * ctor_marker + (trace ? trace->marker : 0));
  }
};
struct MulNative : Mul {
  inline static int preparations = 0;
  MulNative(Tensor a, double alpha, Tensor out) : Mul(a, alpha, out) {
    ++preparations;
  }
  void operator()(Tensor, Tensor, Tensor) const override {}
  void operator()(Tensor, double alpha, Tensor out) const override {
    *static_cast<float *>(out.data()) = std::signbit(alpha) ? -1.f : 1.f;
  }
};
struct RowNative : RowL2Normalize {
  inline static int preparations = 0;
  RowNative(Tensor a, double eps, Tensor out) : RowL2Normalize(a, eps, out) {
    ++preparations;
  }
  void operator()(Tensor, double eps, Tensor out) const override {
    *static_cast<float *>(out.data()) = std::signbit(eps) ? -1.f : 1.f;
  }
};
void add_routes(sdk::Registry &registry, bool pinned) {
  if (pinned)
    compat::Binding<Add>::add<AddNative>(registry, "probe.pinned",
                                         Device::Type::kCpu, 0,
                                         compat::legacy_interface_only);
  else
    compat::Binding<Add>::add<AddNative>(registry, "probe.ordinary",
                                         Device::Type::kCpu, 0);
}
} // namespace infini::ops::configuration_test
namespace infini::ops::sdk {
const Registry &global_registry() {
  static auto registry = [] {
    auto value = std::make_unique<Registry>();
    configuration_test::add_routes(*value, true);
    compat::Binding<Add>::add<configuration_test::AddNative>(
        *value, "probe.ordinary.1", Device::Type::kCpu, 1);
    compat::Binding<Mul>::add<configuration_test::MulNative>(
        *value, "probe.mul", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    compat::Binding<RowL2Normalize>::add<configuration_test::RowNative>(
        *value, "probe.row", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    value->freeze();
    return value;
  }();
  return *registry;
}
} // namespace infini::ops::sdk

int main() {
  using namespace infini::ops;
  using namespace infini::ops::configuration_test;
  using Full = compat::AddOverload0;
  using Family = Full::ExecutionFamily;
  try {
    {
      TraceConfig config;
      auto helper = std::make_unique<InternalNative>();
      OperatorBase &base = *helper;
      base.set_config(config);
      require(
          config.stats->clones == 1 && config.stats->live == 1 &&
              helper->marker() == 2,
          "non-catalog native helper lost its ordinary configuration owner");
      config.throw_clone = true;
      invalid([&] { base.set_config(config); }, "Clone sentinel");
      require(helper->marker() == 2 && config.stats->live == 1,
              "internal helper changed owner after Clone failure");
      config.throw_clone = false;
      config.null_clone = true;
      base.set_config(config);
      require(helper->marker() == -1 && config.stats->live == 0,
              "internal helper null Clone did not clear its owner");
      base.set_handle(Handle{});
    }
    const Device cpu(Device::Type::kCpu);
    float left = 1, right = 2, output = 0;
    const Tensor a(&left, {1}, DataType::kFloat32, cpu);
    const Tensor b(&right, {1}, DataType::kFloat32, cpu);
    const Tensor out(&output, {1}, DataType::kFloat32, cpu);
    const double alpha = 1;
    const Full::Args args{a, b, alpha, out};
    Context context(cpu);
    {
      Config config;
      compat::SelectionConfiguration query(
          config, true, compat::SelectionConfiguration::ProviderRejection::Discard);
      compat::Configuration retained(query.attrs());
      require(!query.attrs().report_provider_rejection() &&
                  retained.report_provider_rejection(),
              "owning configuration retained the temporary query flag");
    }

    // Every copy/move of a borrowed selection detaches immediately. Unknown
    // types retain no source/native owner and fail closed on strict access.
    TraceConfig source;
    std::optional<compat::Configuration> detached;
    {
      compat::SelectionConfiguration session(source, true);
      require(&session.attrs().get() == &source,
              "selection did not borrow original");
      detached.emplace(session.attrs());
      require(source.stats->clones == 0, "borrow copy called virtual Clone");
      invalid([&] { (void)detached->get(); }, "opaque");
      invalid([&] { (void)(*detached == *detached); }, "opaque");
    }
    invalid([&] { (void)detached->get(); }, "opaque");
    Config exact;
    {
      compat::SelectionConfiguration session(exact, true);
      compat::Configuration copied(session.attrs());
      require(&copied.get() != &exact && typeid(copied.get()) == typeid(Config),
              "known snapshot borrowed source");
      exact.set_implementation_index(7);
      require(copied.get().implementation_index() == 0,
              "known snapshot mutated with source");
    }
    {
      compat::Configuration ordinary(source);
      require(source.stats->clones == 1 &&
                  dynamic_cast<const TraceConfig *>(&ordinary.get()),
              "ordinary attrs lost dynamic owning Clone");
    }

    auto stats = std::make_shared<Stats>();
    std::unique_ptr<Operator<Add>> object;
    {
      TraceConfig config;
      config.stats = stats;
      config.set_implementation_index(Config::kAutomaticImplementation);
      // AUTO includes the ordinary slot; use an explicit pinned route here.
      config.set_implementation_index(0);
      require(Add::CanMake(config, a, b, alpha, out) && stats->clones == 0,
              "CanMake cloned config");
      object = Add::Make(config, a, b, alpha, out);
      require(stats->clones == 1 && stats->live == 1,
              "Make did not uniquely clone once");
    }
    (*object)(Handle{}, a, b, alpha, out);
    require(output == 102 && AddNative::last_slot == 0,
            "ctor did not see original or native did not see Clone");
    TraceConfig replacement;
    replacement.marker = 8;
    replacement.set_implementation_index(99);
    object->set_config(replacement);
    require(stats->live == 0, "setter retained old native owner");
    (*object)(Handle{}, a, b, alpha, out);
    require(output == 109 && AddNative::last_slot == 99,
            "setter rebuilt/reselected native or lost Clone value");
    replacement.throw_clone = true;
    invalid([&] { object->set_config(replacement); }, "Clone sentinel");
    (*object)(Handle{}, a, b, alpha, out);
    require(output == 109 && replacement.stats->live == 1,
            "throwing setter changed owner");
    replacement.throw_clone = false;
    replacement.null_clone = true;
    object->set_config(replacement);
    require(replacement.stats->live == 0,
            "null setter did not retire owner immediately");
    (*object)(Handle{}, a, b, alpha, out);
    require(output == 100, "null setter left config live");

    // Exceptions from user query/constructor must not become false or cause
    // an extra Clone. Invalid slots/API-only operators reject before Clone.
    TraceConfig errors;
    errors.throw_query = true;
    invalid([&] { (void)Add::CanMake(errors, a, b, alpha, out); },
            "query sentinel");
    require(errors.stats->clones == 0, "query error cloned config");
    errors.throw_query = false;
    errors.throw_ctor = true;
    invalid([&] { (void)Add::Make(errors, a, b, alpha, out); },
            "constructor sentinel");
    require(errors.stats->clones == 0, "constructor error cloned config");
    errors.set_implementation_index(77);
    errors.throw_clone = true;
    invalid([&] { (void)Add::CanMake(errors, a, b, alpha, out); }, "not active");
    require(errors.stats->clones == 0,
            "CanMake cloned before rejecting an inactive explicit slot");
    errors.throw_clone = false;
    invalid([&] { (void)Add::Make(errors, a, b, alpha, out); }, "not active");
    errors.set_implementation_index(Config::kAutomaticImplementation);
    require(!Fill::CanMake(errors, a, 1.0, out),
            "API-only query unexpectedly supported");
    invalid([&] { (void)Fill::Make(errors, a, 1.0, out); }, "no active");
    require(errors.stats->clones == 0, "missing route cloned config");
    {
      SlotChangingConfig config;
      config.set_implementation_index(1);
      require(!Add::CanMake(config, a, b, alpha, out) &&
                  config.stats->clones == 1 && config.stats->live == 0 &&
                  config.implementation_index() == 77,
              "CanMake reused a slot that changed during the owning Clone");
    }
    for (const bool call : {false, true}) {
      try {
        if (call)
          Fill::Call(Handle{}, errors, a, 1.0, out);
        else
          (void)Fill::Make(errors, a, 1.0, out);
        throw std::runtime_error("missing route did not throw");
      } catch (const std::invalid_argument &error) {
        require(typeid(error) == typeid(std::invalid_argument),
                "internal selection discriminator escaped public API");
      }
    }
    {
      using ScalarMul = compat::MulOverload1;
      GemmConfig precision(GemmConfig::Fp32Precision::FullFp32);
      precision.set_implementation_index(0);
      require(Mul::CanMake(Config{}, a, alpha, out),
              "lightweight capability query rejected a supported route");
      require(!Mul::CanMake(precision, a, alpha, out),
              "lightweight query accepted an unconsumed configuration");
      invalid([&] { (void)Mul::Make(precision, a, alpha, out); },
              "requested operator implementation does not support these parameters");
      invalid([&] { Mul::Call(Handle{}, precision, a, alpha, out); },
              "requested operator implementation does not support these parameters");
      const compat::Configuration attributes(precision);
      const auto support = sdk::global_registry().can_prepare<ScalarMul>(
          context, ScalarMul::Args{a, alpha, out}, attributes,
          Policy{std::string("probe.mul:") + ScalarMul::hash});
      require(!support &&
                  support.reason == "provider does not consume typed configuration",
              "strict capability query lost the provider diagnostic");
      precision.set_implementation_index(77);
      invalid([&] { (void)Mul::CanMake(precision, a, alpha, out); }, "not active");
    }
    {
      sdk::Registry routed;
      compat::Binding<Add>::add<AddNative>(
          routed, "probe.nvidia", Device::Type::kNvidia, 0,
          compat::legacy_interface_only);
      compat::LegacyRegistry::add_route(routed, "Add", Full::key, cpu.type(), 0,
                             std::string("probe.nvidia:") + Full::hash, true);
      routed.freeze();
      const compat::Configuration attributes(Config{});
      require(!compat::LegacyRegistry::can_prepare<Full, sdk::detail::LegacyRejection::Return>(
                  routed, context, args, attributes, 0),
              "lightweight capability query accepted a provider's other device");
    }

    // Unknown unqualified providers preserve a complete owning strict snapshot.
    std::unique_ptr<Operator<Add>> ordinary;
    {
      TraceConfig config;
      config.set_implementation_index(1);
      ordinary = Add::Make(config, a, b, alpha, out);
    }
    (*ordinary)(Handle{}, a, b, alpha, out);
    require(output == 203, "ordinary provider was borrowed/opaque/sliced");
    invalid([&] { ordinary->set_config(Config{}); }, "no configuration update");
    (*ordinary)(Handle{}, a, b, alpha, out);
    require(output == 203, "rejected ordinary setter changed native state");
    const double different_alpha = 2;
    invalid([&] { (*ordinary)(Handle{}, a, b, different_alpha, out); },
            "metadata changed");

    // Pinned unknown configuration projection is the old Key's semantics;
    // no dynamic field reflection or duplicate plan cache is introduced.
    Add::clear_cache();
    TraceConfig cached;
    Add::Call(Handle{}, cached, a, b, alpha, out);
    const int prepared = AddNative::preparations;
    Add::Call(Handle{}, cached, a, b, alpha, out);
    require(cached.stats->clones == 1 && AddNative::preparations == prepared,
            "pinned unknown config bypassed cache");
    Config same_projection;
    Add::Call(Handle{}, same_projection, a, b, alpha, out);
    require(AddNative::preparations == prepared,
            "base/derived old projection diverged");
    Add::Call(Handle{}, cached, a, b, different_alpha, out);
    require(cached.stats->clones == 2,
            "full scalar metadata was dropped from key");
    const double plus_zero = 0.0, minus_zero = -0.0;
    Mul::Call(Handle{}, cached, a, plus_zero, out);
    Mul::Call(Handle{}, cached, a, minus_zero, out);
    Mul::Call(Handle{}, cached, a, plus_zero, out);
    require(MulNative::preparations == 2,
            "Mul signed-zero cache keys collapsed");
    RowL2Normalize::Call(Handle{}, cached, a, plus_zero, out);
    RowL2Normalize::Call(Handle{}, cached, a, minus_zero, out);
    RowL2Normalize::Call(Handle{}, cached, a, plus_zero, out);
    require(RowNative::preparations == 2,
            "RowL2 signed-zero cache keys collapsed");

    // A separate strict snapshot cannot silently validate a mutable native
    // config after legacy updates, including null; the facet stays usable.
    const auto &registry = sdk::global_registry();
    compat::Configuration attrs(Config{});
    auto policy = compat::LegacyRegistry::policy<Full>(registry, context, args, attrs, 0);
    auto plan = registry.prepare<Full>(context, args, attrs, policy);
    invalid(
        [&] {
          plan.update_binding_configuration<compat::ExecutionFamily<Mul>>(
              std::make_unique<Config>());
        },
        "no qualified");
    plan.run(context, args);
    plan.update_binding_configuration<Family>(std::make_unique<Config>());
    invalid([&] { plan.run(context, args); }, "invalidated strict");
    auto moved = std::move(plan);
    require(!plan.has_binding<Family>(), "moved-from binding still live");
    invalid([&] { moved.run(context, args); }, "invalidated strict");
    moved.run_binding<Family>(context,
                              Family::Args{std::in_place_index<0>, args});
    auto destination = registry.prepare<Full>(context, args, attrs, policy);
    destination = std::move(moved);
    invalid([&] { destination.run(context, args); }, "invalidated strict");
    require(!moved.has_binding<Family>(),
            "move assignment retained source binding");
    auto strict = registry.prepare<Full>(
        context, args, attrs,
        Policy{"probe.ordinary.1:" + std::string(Full::hash)});
    invalid(
        [&] {
          strict.update_binding_configuration<Family>(
              std::make_unique<Config>());
        },
        "no qualified");
    strict.run(context, args);
    auto opaque = [&] {
      TraceConfig local;
      compat::SelectionConfiguration selection(local, true);
      return registry.prepare<Full>(context, args, selection.attrs(), policy);
    }();
    invalid([&] { opaque.run(context, args); }, "opaque");
    opaque.run_binding<Family>(context,
                               Family::Args{std::in_place_index<0>, args});
    require(output == 102, "opaque native lost unique config when source died");
    struct DerivedGemm : GemmConfig {
      using GemmConfig::GemmConfig;
    };
    const GemmConfig full(GemmConfig::Fp32Precision::FullFp32);
    DerivedGemm derived;
    require(compat::legacy_configuration_key<Gemm>(derived) ==
                compat::legacy_configuration_key<Gemm>(GemmConfig{}),
            "derived Gemm projection changed default semantics");
    require(!(compat::legacy_configuration_key<Gemm>(full) ==
              compat::legacy_configuration_key<Gemm>(derived)),
            "Gemm precision projection was dropped");
    require(compat::legacy_configuration_key<TopkSoftmax>(
                TopkSoftmaxConfig(-0.f, -0.f)) ==
                compat::legacy_configuration_key<TopkSoftmax>(
                    TopkSoftmaxConfig(0.f, 0.f)),
            "typed config signed-zero hash semantics changed");
    require(!(compat::legacy_configuration_key<FlashAttnWithKvcache>(
                  FlashAttnWithKvcacheConfig(10)) ==
              compat::legacy_configuration_key<FlashAttnWithKvcache>(
                  FlashAttnWithKvcacheConfig(11))),
            "KV bound projection was dropped");

    // Policy memo is only a frozen-registry qualification. Device, slot,
    // ordinary routes, AUTO mixtures, and same-address registry reuse differ.
    require(
        compat::legacy_configuration_qualified<Full>(registry, cpu.type(), 0),
        "pinned route not qualified");
    require(
        !compat::legacy_configuration_qualified<Full>(registry, cpu.type(), 1),
        "ordinary slot acquired qualification");
    require(!compat::legacy_configuration_qualified<Full>(
                registry, Device::Type::kNvidia, 0),
            "device qualification leaked");
    require(!compat::legacy_configuration_qualified<Full>(
                registry, cpu.type(), Config::kAutomaticImplementation),
            "mixed AUTO routes acquired qualification");
    alignas(sdk::Registry) unsigned char storage[sizeof(sdk::Registry)];
    auto *first = new (storage) sdk::Registry;
    add_routes(*first, true);
    first->freeze();
    require(compat::legacy_configuration_qualified<Full>(*first, cpu.type(), 0),
            "first registry qualification failed");
    first->~Registry();
    auto *second = new (storage) sdk::Registry;
    add_routes(*second, false);
    second->freeze();
    require(
        !compat::legacy_configuration_qualified<Full>(*second, cpu.type(), 0),
        "registry-address reuse inherited qualification");
    second->~Registry();
    std::cout
        << "PASS configuration borrow/ownership, constructor/Clone order, "
           "cache projection, strict isolation and qualification memo\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
