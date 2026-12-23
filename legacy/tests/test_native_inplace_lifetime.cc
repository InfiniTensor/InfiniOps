#include <infini/ops.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// Instrumented object ownership only. This does not qualify a mathematical
// kernel, a device backend, or a performance result.
namespace infini::ops::inplace_test {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F call, const char *message) {
  try {
    call();
  } catch (const std::runtime_error &error) {
    require(std::string(error.what()) == message, "wrong failure reason");
    return;
  }
  throw std::runtime_error("expected construction failure");
}
template <class F> void rejects_family(F call) {
  try {
    call();
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()) ==
                "prepared execution family differs from operator",
            "wrong prepared family rejection");
    return;
  }
  throw std::runtime_error("expected prepared family rejection");
}
struct Stats {
  int constructor_entries = 0;
  int completed = 0;
  int native_destroyed = 0;
  int config_clones = 0;
  int config_destroyed = 0;
  int handle_clones = 0;
  int handle_destroyed = 0;
  int executions = 0;
  const void *address = nullptr;
  const Config *constructor_config = nullptr;
  std::size_t constructor_slot = 0;
  bool bad_destructor_address = false;
  std::vector<std::string> events;
};
struct TraceConfig final : Config {
  explicit TraceConfig(Stats &stats) : stats(&stats) {
    set_implementation_index(kAutomaticImplementation);
  }
  Stats *stats;
  bool throw_constructor = false;
  bool throw_clone = false;
  bool cloned = false;
  int marker = 17;
  ~TraceConfig() override {
    if (cloned) {
      ++stats->config_destroyed;
      stats->events.push_back("config-destroyed");
    }
  }
  std::unique_ptr<Config> Clone() const override {
    ++stats->config_clones;
    stats->events.push_back("config-clone");
    if (throw_clone)
      throw std::runtime_error("Config Clone sentinel");
    auto copy = std::make_unique<TraceConfig>(*this);
    copy->cloned = true;
    ++copy->marker;
    return copy;
  }
};
struct TraceHandle final : Handle {
  explicit TraceHandle(Stats &stats) : stats(&stats) {}
  Stats *stats;
  bool cloned = false;
  ~TraceHandle() override {
    if (cloned) {
      ++stats->handle_destroyed;
      stats->events.push_back("handle-destroyed");
    }
  }
  std::unique_ptr<Handle> Clone() const override {
    ++stats->handle_clones;
    auto copy = std::make_unique<TraceHandle>(*this);
    copy->cloned = true;
    return copy;
  }
};
class Native final : public Add {
public:
  Native(const Config &config, Tensor a, Tensor b, double alpha, Tensor out)
      : Add(a, b, alpha, out),
        stats_(dynamic_cast<const TraceConfig &>(config).stats) {
    const auto &trace = dynamic_cast<const TraceConfig &>(config);
    ++stats_->constructor_entries;
    stats_->address = this;
    stats_->constructor_config = &config;
    stats_->constructor_slot = config.implementation_index();
    stats_->events.push_back("constructor");
    if (trace.throw_constructor)
      throw std::runtime_error("native constructor sentinel");
    ++stats_->completed;
  }
  Native(const Native &) = delete;
  Native(Native &&) = delete;
  Native &operator=(const Native &) = delete;
  Native &operator=(Native &&) = delete;
  ~Native() override {
    stats_->bad_destructor_address |= stats_->address != this;
    ++stats_->native_destroyed;
    stats_->events.push_back("native-destroyed");
  }
  static bool supports(const Config &, Tensor, Tensor, double, Tensor) {
    return true;
  }
  void operator()(Tensor, Tensor, double alpha, Tensor out) const override {
    require(this == stats_->address, "native address changed");
    const auto *config = dynamic_cast<const TraceConfig *>(config_ptr_.get());
    require(config && config->cloned && config->marker == 18,
            "native lost the sole dynamic Config Clone");
    require(config->implementation_index() == 7,
            "saved configuration did not normalize the selected slot");
    if (handle_ptr_) {
      const auto *handle = dynamic_cast<const TraceHandle *>(handle_ptr_.get());
      require(handle && handle->cloned && handle->stats == stats_,
              "native lost the dynamic Handle owner");
    }
    ++stats_->executions;
    *static_cast<float *>(out.data()) = static_cast<float>(alpha);
  }

private:
  Stats *stats_;
};
using Contract = compat::AddOverload0;
using Family = Contract::ExecutionFamily;
using Imported = compat::ImportedKernel<Add, Native, Contract, true>;
static_assert(!std::is_copy_constructible_v<Native> &&
              !std::is_move_constructible_v<Native>);
static_assert(!std::is_copy_constructible_v<Imported> &&
              !std::is_move_constructible_v<Imported> &&
              !std::is_move_assignable_v<Imported>);
using Facade = compat::StoredOperator<Add, Contract>;
static_assert(!std::is_copy_constructible_v<Facade> &&
              !std::is_move_constructible_v<Facade> &&
              !std::is_move_assignable_v<Facade>);
template <class T, class = void> struct PublicBinding : std::false_type {};
template <class T>
struct PublicBinding<T,
                     std::void_t<decltype(std::declval<T &>().bind_member_state(
                         std::declval<compat::PlanState &>()))>>
    : std::true_type {};
static_assert(!PublicBinding<Facade>::value,
              "member state binding must remain private and one-time");

template <class Family> struct ProbeState : compat::StoredExecution<Family> {
  inline static int destroyed = 0;
  ProbeState() : compat::StoredExecution<Family>(Device(Device::Type::kCpu)) {}
  ~ProbeState() override { ++destroyed; }
  std::size_t workspace_size_in_bytes() const override { return 0; }
  bool capture_safe() const override { return false; }
  bool has_binding() const override { return false; }
  void reset_owner() noexcept override {}
  void run_binding(const Context &, const typename Family::Args &,
                   const typename Family::InvocationState &) override {
    throw std::logic_error("ownership probe must not execute");
  }
};
using AddState = ProbeState<Family>;
using MulState = ProbeState<compat::ExecutionFamily<Mul>>;
struct MultipleStates final : AddState, MulState {};

struct ThrowingMetadata {
  inline static bool fail_move = false;
  Contract::Metadata value;
  explicit ThrowingMetadata(Contract::Metadata value)
      : value(std::move(value)) {}
  ThrowingMetadata(const ThrowingMetadata &) = default;
  bool operator==(const ThrowingMetadata &other) const { return value == other.value; }
  ThrowingMetadata(ThrowingMetadata &&other) : value(std::move(other.value)) {
    if (fail_move)
      throw std::runtime_error("member state metadata move sentinel");
  }
};
struct ThrowingContract : Contract {
  using Metadata = ThrowingMetadata;
  static Metadata metadata(const Args &args) {
    return Metadata(Contract::metadata(args));
  }
};

void add_route(sdk::Registry &registry) {
  compat::Binding<Add>::add<Native>(registry, "probe.inplace",
                                    Device::Type::kCpu, 7,
                                    compat::legacy_interface_only);
}
struct Inputs {
  Device device{Device::Type::kCpu};
  float left = 1, right = 2, output = 0;
  Tensor a{&left, {1}, DataType::kFloat32, device};
  Tensor b{&right, {1}, DataType::kFloat32, device};
  Tensor out{&output, {1}, DataType::kFloat32, device};
  double alpha = 2;
  Contract::Args args() const { return {a, b, alpha, out}; }
};
sdk::Plan<Contract> prepare(const sdk::Registry &registry,
                            const TraceConfig &config, const Inputs &inputs) {
  const compat::SelectionConfiguration scope(config, true);
  return registry.prepare<Contract>(
      Context(inputs.device), inputs.args(), scope.attrs(),
      Policy{std::string("probe.inplace:") + Contract::hash});
}
void check_success(const Stats &stats, const TraceConfig &source) {
  require(stats.constructor_entries == 1 && stats.completed == 1,
          "native was not constructed exactly once");
  require(stats.constructor_config == &source &&
              stats.constructor_slot == Config::kAutomaticImplementation,
          "constructor did not see the original unnormalized Config");
  require(stats.config_clones == 1 && stats.config_destroyed == 1 &&
              stats.native_destroyed == 1 && !stats.bad_destructor_address,
          "native/config lifetime count or native address changed");
  require(source.implementation_index() == Config::kAutomaticImplementation,
          "normalization mutated the caller Config");
}
void check_final_order(const Stats &stats, bool handle) {
  std::vector<std::string> expected{"constructor", "config-clone",
                                    "native-destroyed", "config-destroyed"};
  if (handle)
    expected.push_back("handle-destroyed");
  require(stats.events == expected, "native/config/handle destruction order");
}
} // namespace infini::ops::inplace_test

namespace infini::ops::sdk {
const Registry &global_registry() {
  static const auto registry = [] {
    auto result = std::make_unique<Registry>();
    inplace_test::add_route(*result);
    result->freeze();
    return result;
  }();
  return *registry;
}
} // namespace infini::ops::sdk

int main() {
  using namespace infini::ops;
  using namespace infini::ops::inplace_test;
  try {
    sdk::Registry registry;
    add_route(registry);
    registry.freeze();
    Inputs inputs;
    int cases = 0;
    {
      Stats stats;
      TraceConfig config(stats);
      config.throw_constructor = true;
      rejects([&] { auto plan = prepare(registry, config, inputs); },
              "native constructor sentinel");
      require(stats.constructor_entries == 1 && stats.completed == 0 &&
                  stats.native_destroyed == 0 && stats.config_clones == 0 &&
                  stats.config_destroyed == 0,
              "failed native constructor destroyed an unconstructed object");
      ++cases;
    }
    {
      Stats stats;
      TraceConfig config(stats);
      config.throw_clone = true;
      rejects([&] { auto plan = prepare(registry, config, inputs); },
              "Config Clone sentinel");
      require(stats.completed == 1 && stats.native_destroyed == 1 &&
                  stats.config_clones == 1 && stats.config_destroyed == 0,
              "Clone failure failed to retire the completed native once");
      require(stats.events == std::vector<std::string>{"constructor",
                                                       "config-clone",
                                                       "native-destroyed"},
              "Clone failure changed unwind order");
      ++cases;
    }
    {
      Stats stats;
      TraceConfig config(stats);
      TraceHandle handle(stats);
      {
        auto original = prepare(registry, config, inputs);
        const void *address = stats.address;
        auto moved = std::move(original);
        require(!original.has_binding<Family>() && moved.has_binding<Family>(),
                "moved-from Plan retained a binding");
        auto owner = handle.Clone();
        bool pending = true;
        compat::InvocationState state{
            compat::InvocationState::Mode::LegacyObject, &owner, &pending};
        const auto args = inputs.args();
        moved.run_binding<Family>(Context(inputs.device), Family::Args{args},
                                  state);
        require(stats.address == address && !owner && !pending &&
                    stats.executions == 1 && inputs.output == 2,
                "Plan move changed native address or Handle transfer");
      }
      check_success(stats, config);
      require(stats.handle_clones == 1 && stats.handle_destroyed == 1,
              "consumed native Handle was not destroyed exactly once");
      check_final_order(stats, true);
      ++cases;
    }
    {
      Stats source_stats, target_stats;
      TraceConfig source_config(source_stats), target_config(target_stats);
      {
        auto source = prepare(registry, source_config, inputs);
        auto target = prepare(registry, target_config, inputs);
        const void *address = source_stats.address;
        target = std::move(source);
        require(target_stats.native_destroyed == 1 &&
                    target_stats.config_destroyed == 1 &&
                    source_stats.native_destroyed == 0,
                "Plan assignment did not retire only the replaced native");
        require(!source.has_binding<Family>(),
                "move-assigned source retained its binding");
        const auto args = inputs.args();
        target.run_binding<Family>(
            Context(inputs.device), Family::Args{args},
            {compat::InvocationState::Mode::LegacyObject});
        require(source_stats.address == address && source_stats.executions == 1,
                "Plan assignment moved or reconstructed the native object");
      }
      check_success(source_stats, source_config);
      check_success(target_stats, target_config);
      check_final_order(source_stats, false);
      check_final_order(target_stats, false);
      ++cases;
    }
    for (bool consume : {false, true}) {
      Stats stats;
      TraceConfig config(stats);
      TraceHandle handle(stats);
      {
        auto wrapper =
            Add::Make(config, inputs.a, inputs.b, inputs.alpha, inputs.out);
        auto *fused = dynamic_cast<Facade *>(wrapper.get());
        require(fused, "Make did not use the single-allocation member facade");
        const auto object_begin = reinterpret_cast<std::uintptr_t>(fused);
        const auto state_address =
            reinterpret_cast<std::uintptr_t>(&wrapper->prepared_state());
        require(state_address >= object_begin &&
                    state_address + sizeof(compat::StoredPlan<Contract>) <=
                        object_begin + sizeof(Facade),
                "prepared state is not contained in its owning facade");
        wrapper->set_handle(handle);
        if (consume)
          (*wrapper)(inputs.a, inputs.b, inputs.alpha, inputs.out);
        require(stats.handle_clones == 1 && stats.handle_destroyed == 0,
                "wrapper prematurely destroyed its Handle Clone");
      }
      check_success(stats, config);
      require(stats.handle_destroyed == 1 &&
                  stats.executions == (consume ? 1 : 0),
              "pending/consumed wrapper Handle lifetime differs");
      check_final_order(stats, true);
      ++cases;
    }
    {
      rejects_family(
          [] { Operator<Add> wrapper{std::unique_ptr<compat::PlanState>{}}; });
      ++cases;
    }
    {
      const int before = MulState::destroyed;
      rejects_family(
          [] { Operator<Add> wrapper(std::make_unique<MulState>()); });
      require(MulState::destroyed == before + 1,
              "wrong-family owner was leaked or destroyed twice");
      ++cases;
    }
    {
      const int before_add = AddState::destroyed;
      const int before_mul = MulState::destroyed;
      rejects_family([] {
        auto complete = std::make_unique<MultipleStates>();
        auto *wrong_branch = static_cast<MulState *>(complete.get());
        complete.release();
        Operator<Add> wrapper{std::unique_ptr<compat::PlanState>(wrong_branch)};
      });
      require(AddState::destroyed == before_add + 1 &&
                  MulState::destroyed == before_mul + 1,
              "wrong MI branch was accepted or destroyed incorrectly");
      ++cases;
    }
    {
      const int before = AddState::destroyed;
      {
        auto state = std::make_unique<AddState>();
        const auto *address = state.get();
        Operator<Add> wrapper(std::move(state));
        require(&wrapper.prepared_state() == address,
                "original owner-taking constructor changed state ownership");
      }
      require(AddState::destroyed == before + 1,
              "original owner-taking constructor did not release its state");
      ++cases;
    }
    {
      Stats stats;
      TraceConfig config(stats);
      rejects_family([&] {
        auto wrong = std::make_unique<compat::StoredOperator<Mul, Contract>>(
            prepare(registry, config, inputs));
      });
      check_success(stats, config);
      check_final_order(stats, false);
      ++cases;
    }
    {
      Stats stats;
      TraceConfig config(stats);
      sdk::Registry throwing;
      compat::add_overload<Add, Native, ThrowingContract, true>(
          throwing, "Add", "probe.inplace", Device::Type::kCpu, 7);
      throwing.freeze();
      const compat::SelectionConfiguration scope(config, true);
      auto plan = throwing.prepare<ThrowingContract>(
          Context(inputs.device), inputs.args(), scope.attrs(),
          Policy{std::string("probe.inplace:") + Contract::hash});
      ThrowingMetadata::fail_move = true;
      rejects(
          [&] {
            auto wrapper =
                std::make_unique<compat::StoredOperator<Add, ThrowingContract>>(
                    std::move(plan));
          },
          "member state metadata move sentinel");
      ThrowingMetadata::fail_move = false;
      require(!plan.has_binding<Family>(),
              "partial member construction retained a dangling source facet");
      check_success(stats, config);
      check_final_order(stats, false);
      ++cases;
    }
    require(cases == 12, "inplace lifetime case inventory changed");
    std::cout << "SIZES operator=" << sizeof(Operator<Add>)
              << " stored_plan=" << sizeof(compat::StoredPlan<Contract>)
              << " fused_facade=" << sizeof(Facade) << '\n';
    std::cout
        << "PASS native_inplace_lifetime cases=12 scope=object_protocol\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
