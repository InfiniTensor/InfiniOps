#include <infini/ops.h>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

// Mechanism tests, not kernel or performance qualification. The strict Plan
// reached through prepared_state() is an unpublished bridge implementation;
// the original public Operator protocol exposes the legacy execution family.
namespace infini::ops::object_only_test {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
template <class Exception = std::invalid_argument, class F>
void rejects(F function, const char *message) {
  try {
    function();
  } catch (const Exception &error) {
    require(typeid(error) == typeid(Exception), "wrong exception type");
    require(std::string(error.what()) == message, "wrong failure reason");
    return;
  }
  throw std::runtime_error("expected failure");
}
constexpr const char *no_snapshot =
    "prepared plan has no strict execution snapshot";
const Device cpu{Device::Type::kCpu};

namespace core {
struct Counts {
  int metadata = 0, copies = 0, comparisons = 0, validate = 0;
  int supports = 0, constructors = 0, destroyed = 0, workspace = 0;
  int executions = 0, allocations = 0;
};
Counts counts;
bool throw_move = false;
struct Metadata {
  int value;
  explicit Metadata(int value) : value(value) { ++counts.metadata; }
  Metadata(Metadata &&other) : value(other.value) {
    if (throw_move)
      throw std::runtime_error("metadata move sentinel");
  }
  Metadata &operator=(Metadata &&other) {
    if (throw_move)
      throw std::runtime_error("metadata move sentinel");
    value = other.value;
    return *this;
  }
};
struct Attrs {
  int value = 0;
  Attrs() = default;
  Attrs(const Attrs &other) : value(other.value) { ++counts.copies; }
  Attrs(Attrs &&) = default;
  Attrs &operator=(Attrs &&) = default;
  bool operator==(const Attrs &other) const {
    ++counts.comparisons;
    return value == other.value;
  }
};
struct Family {
  using Args = int;
};
struct Contract {
  using ExecutionFamily = Family;
  using Args = int;
  using Attrs = core::Attrs;
  using Metadata = core::Metadata;
  static constexpr const char *key = "test.object_only@1";
  static constexpr const char *hash = "test.object_only.fingerprint";
  static constexpr const char *operator_name = "ObjectOnly";
  static Metadata metadata(int value) { return Metadata(value); }
  static bool matches_metadata(int value, const Metadata &stored) {
    return value == stored.value;
  }
  static Support validate(const Context &, int value, const Attrs &, bool) {
    ++counts.validate;
    return value < 0 ? Support::No("metadata sentinel") : Support::Yes();
  }
};
struct Plain : sdk::Kernel<Contract> {
  Plain() { ++counts.constructors; }
  ~Plain() override { ++counts.destroyed; }
  std::size_t workspace_size_in_bytes() const override {
    ++counts.workspace;
    return 16;
  }
  void execute(const Context &, const int &, const Attrs &) override {
    ++counts.executions;
  }
};
struct Bound final : Plain, sdk::PreparedExecutionBinding<Family> {
  void execute_binding(const Context &, const int &) override {
    ++counts.executions;
  }
};
void route(sdk::Registry &registry, const char *id, std::size_t slot,
           bool pinned, bool facet) {
  sdk::Provider<Contract> provider;
  provider.id = id;
  provider.contract_hash = Contract::hash;
  provider.supports = [](const Context &, const int &, const Attrs &) {
    ++counts.supports;
    return Support::Yes();
  };
  provider.prepare =
      [facet](const Context &, const int &,
              const Attrs &) -> std::unique_ptr<sdk::Kernel<Contract>> {
    if (facet)
      return std::make_unique<Bound>();
    return std::make_unique<Plain>();
  };
  registry.add(std::move(provider));
  compat::LegacyRegistry::add_route(registry, Contract::operator_name, Contract::key,
                            Device::Type::kCpu, slot, id, pinned);
}
void strict_rejects(sdk::Plan<Contract> &plan, const Attrs &attrs) {
  Context ctx(cpu);
  ctx.acquire_workspace = [](std::size_t) -> WorkspaceLease {
    ++counts.allocations;
    throw std::runtime_error("allocator must not run");
  };
  const Counts before = counts;
  rejects([&] { plan.run(ctx, -1); }, no_snapshot);
  rejects([&] { plan.run(ctx, -1, attrs); }, no_snapshot);
  rejects([&] { plan.call(ctx, -1); }, no_snapshot);
  require(counts.validate == before.validate &&
              counts.comparisons == before.comparisons &&
              counts.supports == before.supports &&
              counts.workspace == before.workspace &&
              counts.allocations == before.allocations &&
              counts.executions == before.executions,
          "strict rejection performed validation or resource work");
}
int run() {
  sdk::Registry registry;
  route(registry, "pinned", 0, true, true);
  route(registry, "ordinary-facet", 1, false, true);
  route(registry, "pinned-no-facet", 2, true, false);
  registry.freeze();
  Context ctx(cpu);
  int workspace[4]{};
  ctx.workspace = workspace;
  ctx.workspace_size_in_bytes = sizeof(workspace);
  Attrs attrs;
  int cases = 0;
  counts = {};
  {
    auto plan = compat::LegacyRegistry::prepare_object<Contract>(
        registry, ctx, 1, attrs, 0, true);
    require(counts.metadata == 0 && counts.copies == 0,
            "object-only preparation materialized strict payload");
    strict_rejects(plan, attrs);
    plan.run_binding<Family>(ctx, 2);
    require(counts.executions == 1, "legacy family stopped executing");
    ++cases;
    auto moved = std::move(plan);
    require(!plan.has_binding<Family>() && moved.has_binding<Family>(),
            "object-only move did not transfer exclusive facet");
    strict_rejects(moved, attrs);
    moved.run_binding<Family>(ctx, 3);
    ++cases;
  }
  require(counts.destroyed == 1, "moved object-only kernel leaked");
  // Each eligibility condition is independent, including a provider that
  // advertises pinned provenance but actually returns no family facet.
  for (const auto &entry : std::vector<std::pair<std::size_t, bool>>{
           {0, false}, {1, true}, {2, true}}) {
    counts = {};
    auto plan = compat::LegacyRegistry::prepare_object<Contract>(
        registry, ctx, 1, attrs, entry.first, entry.second);
    require(counts.metadata == 1 && counts.copies == 1 &&
                counts.constructors == 1,
            "ineligible preparation lost full payload or prepared twice");
    plan.run(ctx, 1, attrs);
    require(counts.executions == 1, "full fallback cannot execute strictly");
    rejects([&] { plan.run(ctx, 2); }, "prepared tensor metadata changed");
    ++cases;
  }
  counts = {};
  {
    auto normal = registry.prepare<Contract>(ctx, 1, attrs, Policy{"pinned"});
    auto legacy = compat::LegacyRegistry::prepare<Contract>(registry, ctx, 1, attrs, 0);
    require(counts.metadata == 2 && counts.copies == 2,
            "public prepare helper lost a strict snapshot");
    normal.run(ctx, 1, attrs);
    legacy.run(ctx, 1, attrs);
    require(counts.executions == 2, "public preparation was restricted");
    ++cases;
  }
  {
    auto full = compat::LegacyRegistry::prepare<Contract>(registry, ctx, 1, attrs, 0);
    auto object = compat::LegacyRegistry::prepare_object<Contract>(
        registry, ctx, 1, attrs, 0, true);
    full = std::move(object);
    strict_rejects(full, attrs);
    full.run_binding<Family>(ctx, 2);
    auto replacement = compat::LegacyRegistry::prepare<Contract>(registry, ctx, 1, attrs, 0);
    full = std::move(replacement);
    full.run(ctx, 1);
    ++cases;
  }
  // Throwing Metadata move must leave neither source nor destination with an
  // executable facet paired with half-assigned state.
  {
    auto source = compat::LegacyRegistry::prepare<Contract>(registry, ctx, 1, attrs, 0);
    auto target = compat::LegacyRegistry::prepare<Contract>(registry, ctx, 1, attrs, 0);
    throw_move = true;
    rejects<std::runtime_error>([&] { target = std::move(source); },
                                "metadata move sentinel");
    throw_move = false;
    require(!source.has_binding<Family>() && !target.has_binding<Family>(),
            "failed full assignment retained a live binding");
    strict_rejects(target, attrs);
    ++cases;
  }
  return cases;
}
} // namespace core

using Contract = compat::AddOverload0;
struct QueryError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};
struct Stats {
  int clones = 0, live = 0, supports = 0, constructors = 0;
  int destroyed = 0, executions = 0, ctor_marker = 0;
  bool throw_query = false, throw_ctor = false, throw_clone = false;
  std::vector<std::string> events;
};
struct TraceConfig final : Config {
  std::shared_ptr<Stats> stats = std::make_shared<Stats>();
  int marker = 1;
  bool cloned = false;
  TraceConfig() { set_implementation_index(0); }
  ~TraceConfig() override {
    if (cloned) {
      --stats->live;
      stats->events.push_back("config-destroyed");
    }
  }
  std::unique_ptr<Config> Clone() const override {
    ++stats->clones;
    stats->events.push_back("clone");
    if (stats->throw_clone)
      throw std::runtime_error("Clone sentinel");
    auto result = std::make_unique<TraceConfig>(*this);
    result->cloned = true;
    ++result->marker;
    ++stats->live;
    return result;
  }
};
class Native final : public Add {
  std::shared_ptr<Stats> stats_;
  compat::TensorSnapshot a_, b_, out_;

public:
  Native(const Config &config, Tensor a, Tensor b, double alpha, Tensor out)
      : Add(a, b, alpha, out),
        stats_(dynamic_cast<const TraceConfig &>(config).stats), a_(a), b_(b),
        out_(out) {
    ++stats_->constructors;
    stats_->events.push_back("constructor");
    stats_->ctor_marker = dynamic_cast<const TraceConfig &>(config).marker;
    if (stats_->throw_ctor)
      throw std::runtime_error("constructor sentinel");
  }
  ~Native() override {
    ++stats_->destroyed;
    stats_->events.push_back("native-destroyed");
  }
  static bool supports(const Config &config, Tensor, Tensor, double, Tensor) {
    const auto &trace = dynamic_cast<const TraceConfig &>(config);
    ++trace.stats->supports;
    trace.stats->events.push_back("supports");
    if (trace.stats->throw_query)
      throw QueryError("query sentinel");
    return true;
  }
  void operator()(Tensor a, Tensor b, double alpha, Tensor out) const override {
    require(a_.matches(a) && b_.matches(b) && out_.matches(out),
            "native metadata did not survive caller views");
    const auto *config = dynamic_cast<const TraceConfig *>(config_ptr_.get());
    require(config && config->cloned, "native lost its Config Clone");
    ++stats_->executions;
    *static_cast<float *>(out.data()) = float(config->marker + alpha);
  }
};
struct Inputs {
  float left = 1, right = 2, output = 0;
  std::vector<std::size_t> shape = std::vector<std::size_t>(12, 1);
  Tensor a{&left, shape, DataType::kFloat32, cpu};
  Tensor b{&right, shape, DataType::kFloat32, cpu};
  Tensor out{&output, shape, DataType::kFloat32, cpu};
  double alpha = 2;
  Contract::Args args() const { return {a, b, alpha, out}; }
};
sdk::Plan<Contract> &internal_plan(Operator<Add> &op) {
  return dynamic_cast<compat::StoredPlan<Contract> &>(op.prepared_state()).plan;
}
void add_routes(sdk::Registry &registry) {
  compat::Binding<Add>::add<Native>(registry, "object.pinned",
                                    Device::Type::kCpu, 0,
                                    compat::legacy_interface_only);
  compat::Binding<Add>::add<Native>(registry, "object.ordinary",
                                    Device::Type::kCpu, 1);
}
int wrappers() {
  int cases = 0;
  Inputs inputs;
  Context ctx(cpu);
  {
    TraceConfig config;
    compat::SelectionConfiguration borrowed(config, true);
    compat::SelectionConfiguration owned(config, false);
    require(borrowed.borrows_source() && !owned.borrows_source(),
            "selection borrowed-state accessor reports policy, not storage");
    ++cases;
  }
  {
    std::unique_ptr<Operator<Add>> op;
    std::shared_ptr<Stats> stats;
    {
      TraceConfig config;
      stats = config.stats;
      Inputs temporary;
      op = Add::Make(config, temporary.a, temporary.b, temporary.alpha,
                     temporary.out);
    }
    require(stats->clones == 1 && stats->live == 1 && stats->ctor_marker == 1,
            "borrowed Make lost the original constructor or sole native Clone");
    rejects([&] { internal_plan(*op).run(ctx, inputs.args()); }, no_snapshot);
    (*op)(inputs.a, inputs.b, inputs.alpha, inputs.out);
    require(inputs.output == 4, "borrowed owner or rebound tensor data lost");
    op.reset();
    require(stats->live == 0 && stats->destroyed == 1,
            "object-only native ownership did not end with facade");
    ++cases;
  }
  // AUTO sees both qualified and ordinary candidates, so its first virtual
  // Clone must remain owned even though slot zero wins with a native facet.
  for (std::size_t slot : {Config::kAutomaticImplementation, std::size_t{1}}) {
    TraceConfig config;
    config.set_implementation_index(slot);
    const auto stats = config.stats;
    auto op = Add::Make(config, inputs.a, inputs.b, inputs.alpha, inputs.out);
    require(stats->clones == 2 && stats->live == 2 && stats->ctor_marker == 2,
            "owning preparation lost its first virtual Clone");
    internal_plan(*op).run(ctx, inputs.args());
    require(inputs.output == 5, "full owning fallback changed native config");
    auto changed_alpha = inputs.alpha + 1;
    Contract::Args changed{inputs.a, inputs.b, changed_alpha, inputs.out};
    rejects([&] { internal_plan(*op).run(ctx, changed); },
            "prepared tensor metadata changed");
    op.reset();
    require(stats->live == 0 && stats->destroyed == 1,
            "full fallback retained a Config owner after destruction");
    ++cases;
  }
  for (int failure = 0; failure != 3; ++failure) {
    TraceConfig config;
    auto &stats = *config.stats;
    stats.throw_query = failure == 0;
    stats.throw_ctor = failure == 1;
    stats.throw_clone = failure == 2;
    auto make = [&] {
      auto unused =
          Add::Make(config, inputs.a, inputs.b, inputs.alpha, inputs.out);
    };
    if (failure == 0)
      rejects<QueryError>(make, "query sentinel");
    else
      rejects<std::runtime_error>(make, failure == 1 ? "constructor sentinel"
                                                     : "Clone sentinel");
    require(stats.supports == 1 && stats.live == 0,
            "failed Make retried selection or leaked config");
    const std::vector<std::string> expected =
        failure == 0   ? std::vector<std::string>{"supports"}
        : failure == 1 ? std::vector<std::string>{"supports", "constructor"}
                       : std::vector<std::string>{"supports", "constructor",
                                                  "clone", "native-destroyed"};
    require(stats.events == expected, "Make failure order changed");
    ++cases;
  }
  {
    TraceConfig config;
    auto &stats = *config.stats;
    Add::clear_cache();
    Add::Call(Handle{}, config, inputs.a, inputs.b, inputs.alpha, inputs.out);
    require(stats.supports == 1 && stats.constructors == 1,
            "qualified cold Call repeated provider support");
    Add::Call(Handle{}, config, inputs.a, inputs.b, inputs.alpha, inputs.out);
    require(stats.supports == 1 && stats.constructors == 1 && stats.executions == 2,
            "static Call stopped reusing its complete cache entry");
    const double changed_alpha = inputs.alpha + 1;
    Add::Call(Handle{}, config, inputs.a, inputs.b, changed_alpha, inputs.out);
    require(stats.supports == 2 && stats.constructors == 2 && stats.executions == 3,
            "static Call lost full scalar cache identity");
    ++cases;
  }
  return cases;
}
} // namespace infini::ops::object_only_test

namespace infini::ops::sdk {
const Registry &global_registry() {
  static const auto registry = [] {
    auto result = std::make_unique<Registry>();
    object_only_test::add_routes(*result);
    result->freeze();
    return result;
  }();
  return *registry;
}
} // namespace infini::ops::sdk

int main() {
  using namespace infini::ops::object_only_test;
  try {
    const int cases = core::run() + wrappers();
    require(cases == 16, "object-only mechanism case count changed");
    std::cout << "PASS " << cases << "/16 legacy object-only boundaries\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
