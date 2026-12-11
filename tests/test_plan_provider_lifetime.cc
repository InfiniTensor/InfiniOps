// Provider closures may own the context/lease borrowed by their kernels.
// No device work, no external strong lease and no reads of freed objects.
#include <infini/ops/provider_sdk.h>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

using namespace infini::ops;
namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
int sequence = 0;
struct Resource;
struct Stats {
  std::string label;
  std::weak_ptr<Resource> observed;
  int resources_destroyed = 0;
  int kernels_constructed = 0;
  int kernels_destroyed = 0;
  int cleanup_after_resource = 0;
  int last_cleanup = 0;
  int resource_death = 0;
  int executions = 0;
  const void *kernel_address = nullptr;
  explicit Stats(std::string name) : label(std::move(name)) {}
  void cleanup(const std::weak_ptr<Resource> &lease) {
    if (lease.expired())
      ++cleanup_after_resource;
    last_cleanup = ++sequence;
  }
};
struct Resource {
  Stats *stats;
  explicit Resource(Stats &value) : stats(&value) {}
  ~Resource() {
    ++stats->resources_destroyed;
    stats->resource_death = ++sequence;
  }
};
struct Arguments {
  int value;
  std::weak_ptr<Resource> lease;
  Stats *stats;
};
struct Metadata {
  inline static bool fail_constructor = false;
  inline static bool fail_move_constructor = false;
  inline static bool fail_assignment = false;
  int value = 0;
  std::weak_ptr<Resource> lease;
  Stats *stats = nullptr;
  bool active = false;
  explicit Metadata(const Arguments &args) {
    if (fail_constructor)
      throw std::runtime_error("metadata constructor sentinel");
    value = args.value;
    lease = args.lease;
    stats = args.stats;
    active = true;
  }
  Metadata(Metadata &&other) {
    if (fail_move_constructor)
      throw std::runtime_error("metadata move constructor sentinel");
    take(other);
  }
  Metadata &operator=(Metadata &&other) {
    if (fail_assignment)
      throw std::runtime_error("metadata assignment sentinel");
    retire();
    take(other);
    return *this;
  }
  ~Metadata() { retire(); }
  bool operator==(const Metadata &other) const { return value == other.value; }

private:
  void retire() {
    if (active) {
      stats->cleanup(lease);
      active = false;
    }
  }
  void take(Metadata &other) {
    value = other.value;
    lease = std::move(other.lease);
    stats = other.stats;
    active = std::exchange(other.active, false);
  }
};
struct Attributes {
  inline static bool fail_copy_constructor = false;
  inline static bool fail_assignment = false;
  int value = 0;
  std::weak_ptr<Resource> lease;
  Stats *stats = nullptr;
  bool active = false;
  // The caller's input is not a Plan snapshot and does not audit cleanup.
  explicit Attributes(const Arguments &args)
      : value(args.value), lease(args.lease), stats(args.stats) {}
  Attributes(const Attributes &other) {
    if (fail_copy_constructor)
      throw std::runtime_error("attributes copy constructor sentinel");
    value = other.value;
    lease = other.lease;
    stats = other.stats;
    active = true;
  }
  Attributes(Attributes &&other) noexcept { take(other); }
  Attributes &operator=(Attributes &&other) {
    if (fail_assignment)
      throw std::runtime_error("attributes move assignment sentinel");
    retire();
    take(other);
    return *this;
  }
  ~Attributes() { retire(); }
  bool operator==(const Attributes &other) const {
    return value == other.value;
  }

private:
  void retire() {
    if (active) {
      stats->cleanup(lease);
      active = false;
    }
  }
  void take(Attributes &other) {
    value = other.value;
    lease = std::move(other.lease);
    stats = other.stats;
    active = std::exchange(other.active, false);
  }
};
struct Family {
  using Args = Arguments;
};
struct Contract {
  static constexpr const char *key = "test.plan.provider-lifetime@1";
  static constexpr const char *hash = "test.plan.provider-lifetime.hash";
  using ExecutionFamily = Family;
  using Args = Arguments;
  using Metadata = ::Metadata;
  using Attrs = Attributes;
  static Metadata metadata(const Args &args) { return Metadata(args); }
  static Support validate(const Context &, const Args &, const Attrs &, bool) {
    return Support::Yes();
  }
};
struct Kernel final : sdk::Kernel<Contract>,
                      sdk::PreparedExecutionBinding<Family> {
  std::weak_ptr<Resource> lease;
  Stats *stats;
  explicit Kernel(const Arguments &args)
      : lease(args.lease), stats(args.stats) {
    ++stats->kernels_constructed;
    stats->kernel_address = this;
  }
  ~Kernel() override {
    stats->cleanup(lease);
    ++stats->kernels_destroyed;
  }
  void execute(const Context &, const Arguments &,
               const Attributes &) override {
    require(!lease.expired(), "execution lost provider resource");
    ++stats->executions;
  }
  void execute_binding(const Context &, const Arguments &) override {
    require(!lease.expired(), "binding lost provider resource");
    require(stats->kernel_address == this, "Plan move relocated the kernel");
    ++stats->executions;
  }
};
using Plan = sdk::Plan<Contract>;
const Context context(Device(Device::Type::kCpu));
Arguments args(Stats &stats, int value = 1) {
  return {value, stats.observed, &stats};
}
void register_provider(sdk::Registry &registry, Stats &stats) {
  auto resource = std::make_shared<Resource>(stats);
  stats.observed = resource;
  sdk::Provider<Contract> descriptor;
  descriptor.id = stats.label;
  descriptor.contract_hash = Contract::hash;
  descriptor.supports = [resource](const Context &, const Arguments &,
                                   const Attributes &) {
    return Support::Yes();
  };
  descriptor.prepare = [resource](const Context &, const Arguments &live,
                                  const Attributes &) {
    return std::make_unique<Kernel>(live);
  };
  registry.add(std::move(descriptor));
  registry.freeze();
}
Plan prepare(Stats &stats, int value = 1) {
  sdk::Registry registry;
  register_provider(registry, stats);
  const auto input = args(stats, value);
  return registry.prepare<Contract>(context, input, Attributes(input));
}
void final_cleanup(const Stats &stats, int kernels = 1) {
  require(stats.kernels_constructed == kernels &&
              stats.kernels_destroyed == kernels,
          "kernel lifetime count differs");
  require(stats.resources_destroyed == 1 && stats.observed.expired(),
          "provider resource leaked or was released more than once");
  require(stats.cleanup_after_resource == 0,
          "kernel or strict cleanup outlived provider resource");
  require(stats.resource_death > stats.last_cleanup,
          "resource was not released after its last dependent cleanup");
}
template <class F> void rejects(F action, const char *expected) {
  try {
    action();
  } catch (const std::runtime_error &error) {
    require(std::string(error.what()) == expected, "exception reason changed");
    return;
  }
  throw std::runtime_error("expected move/construction failure");
}
void rejects_invalid_plan(Plan &plan, const Arguments &input) {
  try {
    plan.run(context, input);
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()) ==
                "prepared plan has no strict execution snapshot",
            "failed assignment exposed another strict failure");
    require(!plan.has_binding<Family>(), "failed assignment retained facet");
    return;
  }
  throw std::runtime_error("failed assignment remained executable");
}
void assignment_case(int failure) {
  Stats target("target"), source("source");
  {
    auto target_plan = prepare(target);
    auto source_plan = prepare(source);
    require(
        target.observed.use_count() == 2 && source.observed.use_count() == 2,
        "probe has an extra strong resource lease outside provider closures");
    Metadata::fail_assignment = failure == 1;
    Attributes::fail_assignment = failure == 2;
    if (failure) {
      rejects([&] { target_plan = std::move(source_plan); },
              failure == 1 ? "metadata assignment sentinel"
                           : "attributes move assignment sentinel");
      rejects_invalid_plan(target_plan, args(source));
      rejects_invalid_plan(source_plan, args(source));
    } else {
      target_plan = std::move(source_plan);
      target_plan.run_binding<Family>(context, args(source));
      require(source.executions == 1, "new kernel was not executable");
    }
    Metadata::fail_assignment = false;
    Attributes::fail_assignment = false;
    final_cleanup(target);
    require(source.resources_destroyed == 0 && source.kernels_destroyed == 0,
            "new provider resource retired before new kernel");
  }
  final_cleanup(target);
  final_cleanup(source);
}
} // namespace
int main() {
  try {
    int cases = 0;
    for (int failure : {0, 1, 2}) {
      assignment_case(failure);
      ++cases;
    }
    {
      Stats stats("self");
      {
        auto plan = prepare(stats);
        Metadata::fail_assignment = true;
        Attributes::fail_assignment = true;
        plan = std::move(plan);
        Metadata::fail_assignment = false;
        Attributes::fail_assignment = false;
        require(stats.kernels_destroyed == 0 && stats.resources_destroyed == 0,
                "self move changed ownership");
        plan.run_binding<Family>(context, args(stats));
      }
      final_cleanup(stats);
      ++cases;
    }
    {
      Stats stats("same-holder");
      {
        auto plans = [&] {
          sdk::Registry registry;
          register_provider(registry, stats);
          const auto first = args(stats, 1), second = args(stats, 2);
          auto target =
              registry.prepare<Contract>(context, first, Attributes(first));
          auto source =
              registry.prepare<Contract>(context, second, Attributes(second));
          return std::make_pair(std::move(target), std::move(source));
        }();
        plans.first = std::move(plans.second);
        require(stats.kernels_destroyed == 1 && stats.resources_destroyed == 0,
                "same-holder assignment retired its shared context");
        plans.first.run_binding<Family>(context, args(stats, 2));
      }
      final_cleanup(stats, 2);
      ++cases;
    }
    for (int failure : {0, 1}) {
      Stats stats(failure ? "attrs-copy-constructor" : "metadata-constructor");
      Metadata::fail_constructor = failure == 0;
      Attributes::fail_copy_constructor = failure == 1;
      rejects([&] { auto plan = prepare(stats); },
              failure ? "attributes copy constructor sentinel"
                      : "metadata constructor sentinel");
      Metadata::fail_constructor = false;
      Attributes::fail_copy_constructor = false;
      final_cleanup(stats);
      ++cases;
    }
    {
      Stats first("first"), second("second"), third("third");
      {
        auto target = prepare(first);
        std::optional<Plan> source(prepare(second));
        Metadata::fail_assignment = true;
        rejects([&] { target = std::move(*source); },
                "metadata assignment sentinel");
        Metadata::fail_assignment = false;
        source.reset();
        final_cleanup(first);
        std::optional<Plan> incoming(prepare(third));
        Metadata::fail_move_constructor = true;
        rejects([&] { target = std::move(*incoming); },
                "metadata move constructor sentinel");
        Metadata::fail_move_constructor = false;
        rejects_invalid_plan(target, args(third));
        rejects_invalid_plan(*incoming, args(third));
        incoming.reset();
        final_cleanup(second);
        require(third.resources_destroyed == 0 && third.kernels_destroyed == 0,
                "failed metadata constructor prematurely retired new kernel");
      }
      final_cleanup(first);
      final_cleanup(second);
      final_cleanup(third);
      ++cases;
    }
    {
      Stats stats("move-constructor");
      {
        auto original = prepare(stats);
        const auto address = stats.kernel_address;
        auto moved = std::move(original);
        require(!original.has_binding<Family>(), "moved-from binding survived");
        require(stats.kernel_address == address &&
                    stats.resources_destroyed == 0,
                "move constructor changed native address or resource");
        moved.run_binding<Family>(context, args(stats));
      }
      final_cleanup(stats);
      ++cases;
    }
    require(cases == 9, "provider lifetime cases were omitted");
    std::cout << "PASS Plan provider resource lifetime " << cases << "/9"
              << std::endl;
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}
