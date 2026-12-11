#include <infini/ops.h>
#include <infini/ops/contracts/add.h>
#include <iostream>
#include <stdexcept>
#include <type_traits>

// Protocol stand-in only. Mathematical qualification uses the independent
// public/modern RMS matrices against the actual pinned CPU/NVIDIA kernels.
using namespace infini::ops;
namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("expected rejection");
}

template <class F> void fails_with(F f, const char *message) {
  try {
    f();
  } catch (const std::runtime_error &error) {
    require(std::string(error.what()) == message, "exception text changed");
    return;
  }
  throw std::runtime_error("expected construction failure");
}

// An actual class-specific allocation counter distinguishes in-place native
// construction from make_unique<Concrete>, without counting unrelated SDK
// allocations. The owned member also observes constructor-unwind cleanup.
class LifetimeNative final : public RmsNorm {
public:
  inline static int native_allocations = 0;
  inline static int destroyed = 0;
  inline static int live_members = 0;
  inline static int destroyed_members = 0;
  inline static bool fail_constructor = false;
  inline static bool fail_clone = false;
  inline static std::uintptr_t constructed_address = 0;
  inline static std::uintptr_t executed_address = 0;
  static void *operator new(std::size_t bytes) {
    ++native_allocations;
    return ::operator new(bytes);
  }
  static void operator delete(void *pointer) noexcept {
    ::operator delete(pointer);
  }
  LifetimeNative(Tensor input, Tensor weight, float eps, Tensor out)
      : RmsNorm(input, weight, eps, out) {
    constructed_address = reinterpret_cast<std::uintptr_t>(this);
    if (fail_constructor)
      throw std::runtime_error("canonical native constructor sentinel");
  }
  LifetimeNative(const LifetimeNative &) = delete;
  LifetimeNative(LifetimeNative &&) = delete;
  ~LifetimeNative() override { ++destroyed; }
  void initialize_config(const Config &config, std::size_t slot) {
    struct ThrowingClone final : Config {
      std::unique_ptr<Config> Clone() const override {
        throw std::runtime_error("canonical native Clone sentinel");
      }
    };
    if (fail_clone)
      OperatorBase::initialize_config(ThrowingClone{}, slot);
    else
      OperatorBase::initialize_config(config, slot);
  }
  void operator()(Tensor input, Tensor, float eps, Tensor out) const override {
    require(input_shape_ == input.shape() && out_shape_ == out.shape() &&
                input_strides_ == input.strides() &&
                out_strides_ == out.strides(),
            "native preparation lost its owning metadata");
    executed_address = reinterpret_cast<std::uintptr_t>(this);
    *static_cast<float *>(out.data()) = eps;
  }

private:
  struct Member {
    Member() { ++live_members; }
    ~Member() {
      --live_members;
      ++destroyed_members;
    }
  } member_;
};

void canonical_lifetime_protocol(const Context &ctx,
                                 const contracts::RmsNorm::Args &args) {
  using C = contracts::RmsNorm;
  using Mapping = compat::RmsNormCanonicalMapping;
  using Kernel =
      compat::CanonicalNativeKernel<RmsNorm, LifetimeNative, Mapping>;
  static_assert(!std::is_copy_constructible_v<Kernel> &&
                !std::is_move_constructible_v<Kernel>);
  const auto make_registry = [] {
    auto registry = std::make_unique<sdk::Registry>();
    compat::add_canonical_native_view<RmsNorm, LifetimeNative, Mapping>(
        *registry, "lifetime.physical", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    registry->freeze();
    return registry;
  };
  auto registry = make_registry();
  const C::Attrs attrs{.125f};
  LifetimeNative::fail_constructor = true;
  fails_with([&] { registry->prepare<C>(ctx, args, attrs); },
             "canonical native constructor sentinel");
  LifetimeNative::fail_constructor = false;
  require(LifetimeNative::live_members == 0 && LifetimeNative::destroyed == 0 &&
              LifetimeNative::destroyed_members == 1,
          "failed native construction leaked or destroyed an unbuilt object");
  LifetimeNative::fail_clone = true;
  fails_with([&] { registry->prepare<C>(ctx, args, attrs); },
             "canonical native Clone sentinel");
  LifetimeNative::fail_clone = false;
  require(LifetimeNative::live_members == 0 && LifetimeNative::destroyed == 1 &&
              LifetimeNative::destroyed_members == 2,
          "post-constructor Clone failure did not destroy native exactly once");
  {
    // Every input object and its storage dies before execution. A Plan keeps
    // only owning metadata/native state, and rebinds to the independent args.
    auto source = [&] {
      float input[] = {3, 4}, weight[] = {1, 1}, output[2] = {};
      const C::Args temporary{
          Tensor(input, {1, 2}, DataType::kFloat32, ctx.device),
          Tensor(weight, {2}, DataType::kFloat32, ctx.device),
          Tensor(output, {1, 2}, DataType::kFloat32, ctx.device)};
      auto local_registry = make_registry();
      return local_registry->prepare<C>(ctx, temporary, attrs);
    }();
    const auto address = LifetimeNative::constructed_address;
    auto moved = std::move(source);
    moved.run(ctx, args);
    require(LifetimeNative::executed_address == address,
            "moving a modern Plan moved its native object");
    auto destination = registry->prepare<C>(ctx, args, C::Attrs{.5f});
    const auto before = LifetimeNative::destroyed;
    destination = std::move(moved);
    require(LifetimeNative::destroyed == before + 1,
            "move assignment did not retire the destination native");
    destination.run(ctx, args);
    require(LifetimeNative::executed_address == address &&
                *static_cast<const float *>(args.out.data()) == .125f,
            "move assignment changed native identity or owning attributes");
  }
  require(LifetimeNative::live_members == 0 && LifetimeNative::destroyed == 3 &&
              LifetimeNative::destroyed_members == 4,
          "canonical Plan native/member destruction was not unique");
  require(LifetimeNative::native_allocations == 0,
          "canonical view separately heap-allocated its native instance");
}

void argument_ownership_protocol(const Context &ctx,
                                 const contracts::RmsNorm::Args &args) {
  using C = contracts::RmsNorm;
  using Mapping = compat::RmsNormCanonicalMapping;
  static_assert(std::is_same_v<decltype(C::Args::input), Tensor> &&
                std::is_same_v<decltype(C::Args::weight), Tensor> &&
                std::is_same_v<decltype(C::Args::out), Tensor>);
  using Function = void (*)(const Context &, const Tensor &, const Tensor &,
                            const Tensor &, C::Attrs, const Policy &);
  using Prepare =
      sdk::Plan<C> (*)(const Context &, const Tensor &, const Tensor &,
                       const Tensor &, C::Attrs, const Policy &);
  static_assert(std::is_same_v<decltype(&functional::rms_norm), Function>);
  static_assert(
      std::is_same_v<decltype(&functional::prepare_rms_norm), Prepare>);
  // Historical Add's public value-parameter and owning-Args signatures stay.
  using AddFunction = void (*)(const Context &, Tensor, Tensor, Tensor,
                               contracts::Add::Attrs, const Policy &);
  static_assert(std::is_same_v<decltype(&functional::add), AddFunction>);
  static_assert(std::is_same_v<decltype(contracts::Add::Args::input), Tensor>);

  // This exceeds RT's inline metadata capacity. Args still owns the overflow
  // storage after all source views and source shape vectors have died. It is a
  // metadata ownership check, not a claim that rank 10 RMS is executable.
  const auto owned = [&] {
    Tensor::Shape shape(10, 1);
    shape[9] = 2;
    const Tensor input(nullptr, shape, DataType::kFloat32, ctx.device),
        weight(nullptr, {2}, DataType::kFloat32, ctx.device),
        output(nullptr, shape, DataType::kFloat32, ctx.device);
    return C::Args{input, weight, output};
  }();
  require(owned.input.ndim() == 10 && owned.input.size(-1) == 2 &&
              owned.input.stride(-1) == 1 &&
              owned.out.shape() == owned.input.shape(),
          "public owning Args retained a dead metadata reference");
  const C::Attrs attrs{.375f};
  const auto mapped = Mapping::arguments(owned, attrs);
  static_assert(
      std::is_same_v<decltype(mapped), const Mapping::Invocation::Args>);
  require(&std::get<0>(mapped) == &owned.input &&
              &std::get<1>(mapped) == &owned.weight &&
              &std::get<2>(mapped) == &attrs.eps &&
              &std::get<3>(mapped) == &owned.out,
          "canonical mapping copied values or referenced a temporary");

  // Temporaries live through the synchronous full expression. Neither the
  // wrapper nor the returned Plan retains these Tensor objects or Attrs.
  functional::rms_norm(ctx, Tensor(args.input), Tensor(args.weight),
                       Tensor(args.out), C::Attrs{.375f});
  require(*static_cast<const float *>(args.out.data()) == 10.375f,
          "functional temporary-argument invocation failed");
  auto plan =
      functional::prepare_rms_norm(ctx, Tensor(args.input), Tensor(args.weight),
                                   Tensor(args.out), C::Attrs{.625f});
  plan.run(ctx, args);
  require(*static_cast<const float *>(args.out.data()) == 10.625f,
          "prepared Plan retained temporary argument/attribute references");
}
struct ConstructionConfig final : Config {
  explicit ConstructionConfig(float value) : value(value) {}
  float value;
  bool requires_config_aware_provider() const override { return true; }
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<ConstructionConfig>(*this);
  }
};
struct ConstructionMapping : compat::RmsNormCanonicalMapping {
  static ConstructionConfig config(const Contract::Attrs &attrs) {
    return ConstructionConfig(attrs.eps * 8);
  }
};
// Configuration must reach construction, not just the later Config clone.
// Also cover a provider that intentionally has no unconfigured constructor.
class ConfigOnlyNative : public RmsNorm {
public:
  ConfigOnlyNative(const Config &config, Tensor x, Tensor w, float eps, Tensor y)
      : RmsNorm(x, w, eps, y),
        prepared_value_(dynamic_cast<const ConstructionConfig &>(config).value) {}
  void operator()(Tensor, Tensor, float eps, Tensor out) const override {
    *static_cast<float *>(out.data()) = prepared_value_ + eps;
  }
private:
  float prepared_value_;
};
class DualConstructorNative final : public ConfigOnlyNative {
public:
  using ConfigOnlyNative::ConfigOnlyNative;
  DualConstructorNative(Tensor x, Tensor w, float eps, Tensor y)
      : ConfigOnlyNative(ConstructionConfig(-100), x, w, eps, y) {}
};
void canonical_configuration_protocol(const Context &ctx,
                                      const contracts::RmsNorm::Args &args) {
  using C = contracts::RmsNorm;
  sdk::Registry registry;
  compat::add_canonical_native_view<RmsNorm, ConfigOnlyNative, ConstructionMapping>(
      registry, "config.only", Device::Type::kCpu, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<RmsNorm, DualConstructorNative, ConstructionMapping>(
      registry, "config.dual", Device::Type::kCpu, 1, compat::legacy_interface_only);
  registry.freeze();
  for (const auto *id : {"config.only", "config.dual"}) {
    auto plan = registry.prepare<C>(ctx, args, C::Attrs{.25f},
        Policy{std::string(id) + ":" + C::hash});
    plan.run(ctx, args);
    require(*static_cast<const float *>(args.out.data()) == 2.25f,
            "canonical provider ignored config-aware construction");
  }
}

template <int Id> class Native final : public RmsNorm {
public:
  inline static int prepared = 0;
  inline static int executed = 0;
  inline static int destroyed = 0;
  Native(Tensor a, Tensor w, float eps, Tensor out) : RmsNorm(a, w, eps, out) {
    ++prepared;
  }
  Native(Tensor a, Tensor w, Tensor out) : Native(a, w, 1e-6f, out) {}
  ~Native() override { ++destroyed; }
  static bool supports(Tensor, Tensor, float eps, Tensor) {
    return Id != 41 || eps <= .5f;
  }
  static bool supports(Tensor, Tensor, Tensor) { return true; }
  void operator()(Tensor, Tensor, float eps, Tensor out) const override {
    ++executed;
    *static_cast<float *>(out.data()) = Id + eps;
  }
};

// Count the actual Registry/Plan entry points, rather than a direct call to a
// provider callback. The stand-in reuses the complete public RMS validator.
struct CountingContract : contracts::RmsNorm {
  inline static constexpr const char *key = "test.rms.validation-count@1";
  inline static int validations = 0;
  static Support validate(const Context &ctx, const Args &args,
                          const Attrs &attrs, bool execution) {
    ++validations;
    return contracts::RmsNorm::validate(ctx, args, attrs, execution);
  }
};
struct CountingMapping : compat::RmsNormCanonicalMapping {
  using Contract = CountingContract;
  inline static int qualifications = 0;
  static Support supports(const Context &ctx, const Contract::Args &args,
                          const Contract::Attrs &attrs) {
    ++qualifications;
    return compat::RmsNormCanonicalMapping::supports(ctx, args, attrs);
  }
};

struct ConfiguredMapping : CountingMapping {
  static GemmConfig config(const Contract::Attrs &attrs) {
    using Precision = GemmConfig::Fp32Precision;
    return GemmConfig(attrs.eps > .5f ? Precision::FullFp32 : Precision::DefaultFast);
  }
};

class ConfiguredNative final : public RmsNorm {
public:
  using RmsNorm::RmsNorm;
  static bool supports(const Config &config, Tensor, Tensor, float, Tensor) {
    return GemmConfig::PrecisionFrom(config) == GemmConfig::Fp32Precision::FullFp32;
  }
  void operator()(Tensor a, Tensor w, float eps, Tensor out) const override {
    require(config_ptr_ && supports(*config_ptr_, a, w, eps, out),
            "canonical prepare lost the native config when binding execution");
    *static_cast<float *>(out.data()) = eps;
  }
};

void validation_protocol(const Context &ctx,
                         const contracts::RmsNorm::Args &args,
                         const contracts::RmsNorm::Attrs &attrs) {
  {
    sdk::Registry registry;
    compat::add_canonical_native_view<RmsNorm, ConfiguredNative, ConfiguredMapping, true>(
        registry, "configured.physical", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    registry.freeze();
    require(!registry.can_prepare<CountingContract>(ctx, args, {.25f}),
            "canonical query used the wrong native config");
    auto configured = registry.prepare<CountingContract>(ctx, args, {.75f});
    configured.run(ctx, args);
    require(*static_cast<const float *>(args.out.data()) == .75f,
            "canonical config-aware plan did not execute");
  }
  {
    sdk::Registry registry;
    compat::add_canonical_native_view<RmsNorm, Native<41>, CountingMapping, true>(
        registry, "checked.physical", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    registry.freeze();
    require(static_cast<bool>(registry.can_prepare<CountingContract>(ctx, args, {.25f})),
            "native capability check rejected a supported conversion");
    require(!registry.can_prepare<CountingContract>(ctx, args, {.75f}),
            "canonical view ignored the concrete native support predicate");
    rejects([&] { registry.prepare<CountingContract>(ctx, args, {.75f}); });
    require(Native<41>::prepared == 0, "native preparation ran after capability rejection");
  }
  sdk::Registry registry;
  compat::add_canonical_native_view<RmsNorm, Native<40>, CountingMapping>(
      registry, "counted.physical", Device::Type::kCpu, 0,
      compat::legacy_interface_only);
  registry.freeze();
  auto clear = [] {
    CountingContract::validations = CountingMapping::qualifications = 0;
  };
  auto counts = [](int validations, int qualifications) {
    require(CountingContract::validations == validations &&
                CountingMapping::qualifications == qualifications,
            "public validation was duplicated, skipped, or reordered");
  };
  clear();
  require(static_cast<bool>(
              registry.can_prepare<CountingContract>(ctx, args, attrs)),
          "counted public query failed");
  counts(1, 1);
  clear();
  auto plan = registry.prepare<CountingContract>(ctx, args, attrs);
  counts(1, 1);
  clear();
  plan.run(ctx, args);
  counts(1, 1);
  clear();
  plan.call(ctx, args);
  counts(1, 1);

  const Tensor invalid_weight(const_cast<void *>(args.weight.data()), {3},
                              args.weight.dtype(), args.weight.device());
  const CountingContract::Args invalid{args.input, invalid_weight, args.out};
  const auto executed = Native<40>::executed;
  const auto prepared = Native<40>::prepared;
  clear();
  require(!registry.can_prepare<CountingContract>(ctx, invalid, attrs),
          "invalid contract metadata reached native query");
  counts(1, 0);
  clear();
  rejects([&] { registry.prepare<CountingContract>(ctx, invalid, attrs); });
  counts(1, 0);
  clear();
  rejects([&] { plan.run(ctx, invalid); });
  counts(1, 0);
  const Tensor resized_input(const_cast<void *>(args.input.data()), {2, 1},
                             args.input.dtype(), args.input.device()),
      resized_weight(const_cast<void *>(args.weight.data()), {1},
                     args.weight.dtype(), args.weight.device()),
      resized_out(const_cast<void *>(args.out.data()), {2, 1}, args.out.dtype(),
                  args.out.device());
  const CountingContract::Args changed_metadata{resized_input, resized_weight,
                                                resized_out};
  clear();
  rejects([&] { plan.run(ctx, changed_metadata); });
  counts(1, 0);
  require(Native<40>::prepared == prepared && Native<40>::executed == executed,
          "invalid metadata reached native construction/execution");

  auto live_context = ctx;
  live_context.stream = reinterpret_cast<void *>(std::uintptr_t{1});
  clear();
  rejects([&] { plan.run(live_context, args); });
  counts(1, 1);
  clear();
  rejects([&] { plan.run(live_context, args); });
  counts(1, 1);
  require(Native<40>::executed == executed,
          "native context qualification was incorrectly cached");
  clear();
  plan.run(ctx, args);
  counts(1, 1);
  require(Native<40>::executed == executed + 1,
          "failed live-context qualification corrupted the plan");
}
} // namespace
namespace infini::ops::sdk {
const Registry &global_registry() {
  static const auto registry = [] {
    auto result = std::make_unique<Registry>();
    compat::Binding<RmsNorm>::add<Native<10>>(*result, "physical.zero",
                                              Device::Type::kCpu, 0,
                                              compat::legacy_interface_only);
    compat::Binding<RmsNorm>::add<Native<20>>(*result, "ordinary.one",
                                              Device::Type::kCpu, 1);
    compat::Binding<RmsNorm>::add<Native<30>>(*result, "physical.two",
                                              Device::Type::kCpu, 2,
                                              compat::legacy_interface_only);
    result->freeze();
    return result;
  }();
  return *registry;
}
} // namespace infini::ops::sdk
int main() {
  try {
    using C = contracts::RmsNorm;
    using Family = compat::ExecutionFamily<RmsNorm>;
    const Device cpu(Device::Type::kCpu);
    const Context ctx(cpu);
    float values[] = {1, 2}, weights[] = {1, 1}, result[2] = {};
    const Tensor a(values, {1, 2}, DataType::kFloat32, cpu),
        w(weights, {2}, DataType::kFloat32, cpu),
        out(result, {1, 2}, DataType::kFloat32, cpu);
    const C::Args args{a, w, out};
    const C::Attrs attrs{.25f};
    validation_protocol(ctx, args, attrs);
    const auto &registry = sdk::global_registry();
    require(registry.provider_ids<C>().size() == 2,
            "ordinary facade acquired modern qualification");
    require(registry.provider_ids<compat::RmsNormOverload0>().size() == 3 &&
                registry.provider_ids<compat::RmsNormOverload1>().size() == 3,
            "legacy facade routes changed");
    require(compat::LegacyRegistry::indices(registry, "RmsNorm", cpu.type()) ==
                std::vector<std::size_t>{0, 1, 2},
            "legacy slot identities changed");
    const auto before = Native<10>::prepared;
    {
      auto modern = functional::prepare_rms_norm(ctx, a, w, out, attrs);
      require(modern.provider_id() == "physical.zero:" + std::string(C::hash),
              "later view stole device default");
      require(!modern.has_binding<Family>(),
              "modern Plan acquired legacy execution facet");
      require(Native<10>::prepared == before + 1,
              "modern preparation constructed multiple native instances");
      modern.run(ctx, args);
      require(result[0] == 10.25f,
              "canonical arguments were mapped incorrectly");
      rejects([&] { modern.run(ctx, args, C::Attrs{.5f}); });
      rejects([&] {
        modern.run_binding<Family>(
            ctx,
            Family::Args{std::in_place_index<0>,
                         compat::RmsNormOverload0::Args{a, w, attrs.eps, out}});
      });
      auto selected = registry.prepare<C>(
          ctx, args, attrs, Policy{"physical.two:" + std::string(C::hash)});
      selected.run(ctx, args);
      require(result[0] == 30.25f,
              "explicit modern view selected another physical provider");
    }
    require(Native<10>::destroyed == 1 && Native<30>::destroyed == 1,
            "modern Plan did not uniquely own native lifetime");
    Config config;
    config.set_implementation_index(0);
    auto legacy = RmsNorm::Make(config, a, w, .25f, out);
    (*legacy)(Handle{}, a, w, .5f, out);
    require(result[0] == 10.5f, "legacy live epsilon changed");
    (*legacy)(Handle{}, a, w, out);
    require(result[0] == 10.25f, "legacy short epsilon lost constructor state");
    const Tensor mixed_weight(weights, {2}, DataType::kFloat16, cpu);
    require(RmsNorm::CanMake(config, a, mixed_weight, .25f, out),
            "modern native domain narrowed legacy CanMake");
    require(!registry.can_prepare<C>(ctx, {a, mixed_weight, out}, attrs),
            "modern native dtype qualifier was bypassed");
    // Pure metadata queries: these devices/stream values are never executed or
    // used to allocate storage. Public mathematics is independent of the
    // currently compiled RT backend and of a pinned provider's restrictions.
    const auto queries_before = Native<10>::prepared;
    const Device future_device(Device::Type::kMoore, 0);
    const Context future_ctx(future_device);
    const Tensor future_input(nullptr, {1, 2}, DataType::kFloat32,
                              future_device),
        future_weight(nullptr, {2}, DataType::kFloat32, future_device),
        future_out(nullptr, {1, 2}, DataType::kFloat32, future_device);
    const C::Args future_args{future_input, future_weight, future_out};
    require(
        static_cast<bool>(C::validate(future_ctx, future_args, attrs, false)),
        "public contract hard-codes the current provider devices");
    require(registry.provider_ids<C>(future_device.type()).empty(),
            "query manufactured an unavailable hardware implementation");
    rejects([&] { registry.prepare<C>(future_ctx, future_args, attrs); });
    require(!registry.can_prepare<C>(
                future_ctx, future_args, attrs,
                Policy{"physical.zero:" + std::string(C::hash)}),
            "a future device silently fell back to a CPU provider");
    const Device alternate_cpu(Device::Type::kCpu, 1);
    const Context alternate_ctx(alternate_cpu);
    const C::Args alternate_args{
        Tensor(nullptr, {1, 2}, DataType::kFloat32, alternate_cpu),
        Tensor(nullptr, {2}, DataType::kFloat32, alternate_cpu),
        Tensor(nullptr, {1, 2}, DataType::kFloat32, alternate_cpu)};
    require(static_cast<bool>(
                C::validate(alternate_ctx, alternate_args, attrs, false)),
            "CPU index restriction leaked into public mathematics");
    require(!registry.can_prepare<C>(alternate_ctx, alternate_args, attrs),
            "pinned CPU index qualification was lost");
    Context stream_ctx(cpu);
    stream_ctx.stream = result; // Opaque sentinel, query only; never executed.
    require(static_cast<bool>(C::validate(stream_ctx, args, attrs, false)),
            "CPU stream restriction leaked into public mathematics");
    require(!registry.can_prepare<C>(stream_ctx, args, attrs),
            "pinned CPU stream qualification was lost");
    const Device nvidia(Device::Type::kNvidia, 0);
    const Context nvidia_ctx(nvidia);
    const C::Args f64_args{Tensor(nullptr, {1, 2}, DataType::kFloat64, nvidia),
                           Tensor(nullptr, {2}, DataType::kFloat64, nvidia),
                           Tensor(nullptr, {1, 2}, DataType::kFloat64, nvidia)};
    require(static_cast<bool>(C::validate(nvidia_ctx, f64_args, attrs, false)),
            "native NVIDIA dtype restriction leaked into the public contract");
    require(
        !compat::RmsNormCanonicalMapping::supports(nvidia_ctx, f64_args, attrs),
        "private NVIDIA dtype qualification was lost");
    const std::size_t oversized_rows = static_cast<std::size_t>(1) << 31;
    const C::Args grid_args{
        Tensor(nullptr, {oversized_rows, 1}, DataType::kFloat32, nvidia),
        Tensor(nullptr, {1}, DataType::kFloat32, nvidia),
        Tensor(nullptr, {oversized_rows, 1}, DataType::kFloat32, nvidia)};
    require(static_cast<bool>(C::validate(nvidia_ctx, grid_args, attrs, false)),
            "native grid restriction leaked into the public contract");
    require(!compat::RmsNormCanonicalMapping::supports(nvidia_ctx, grid_args,
                                                       attrs),
            "private NVIDIA grid qualification was lost");
    require(Native<10>::prepared == queries_before,
            "a metadata-only unsupported query constructed a native object");
    canonical_lifetime_protocol(ctx, args);
    argument_ownership_protocol(ctx, args);
    canonical_configuration_protocol(ctx, args);
    std::cout
        << "PASS canonical/native view identity, explicit defaults, strict "
           "isolation, legacy epsilon, unique native ownership and query-only "
           "public/private device-domain separation\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
