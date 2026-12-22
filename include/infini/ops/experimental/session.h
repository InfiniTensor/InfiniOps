#pragma once
#include <thread>
#include <infini/ops/experimental/tuning_artifact.h>

namespace infini::ops::experimental::tuning {

// Separate measurement regimes even when they share an execution mode.
// Include the runner version, numerical policy and implementation manifest
// in deployment. IOT1 still requires the exact DeviceTarget identity.
enum class Lifetime { PerCall = 0, Retained = 1, ColdWindow = 2, HotGraph = 3, ColdGraph = 4 };
enum class Objective { Latency = 0, Throughput = 1 };

struct MeasurementProfile {
  Lifetime lifetime;
  Objective objective;
  std::size_t calls;
  std::size_t concurrency;

  std::string deployment_id(const std::string &deployment) const {
    if (deployment.empty() || !calls || !concurrency || concurrency > calls ||
        (objective == Objective::Latency && concurrency != 1))
      throw std::invalid_argument("inconsistent measurement scope");
    return "measure-v1/" + std::to_string(int(lifetime)) +
           "/" + std::to_string(int(objective)) + "/" +
           std::to_string(calls) + "/" + std::to_string(concurrency) +
           "/" + deployment;
  }

  Scope scope(const DeviceTarget &target, const std::string &deployment,
              ExecutionMode mode, std::size_t workspace) const {
    const bool graph = lifetime == Lifetime::HotGraph || lifetime == Lifetime::ColdGraph;
    if ((mode != ExecutionMode::Eager && mode != ExecutionMode::DeviceGraph) ||
        graph != (mode == ExecutionMode::DeviceGraph))
      throw std::invalid_argument("inconsistent measurement scope");
    return {target.environment(deployment_id(deployment)), mode, workspace};
  }
};

enum class Route { Product, Explicit, Tuned, Decomposition };
struct Probe {
  Route route;
  // Success is provisional. Only the actual plan proves budget and capture.
  Support eligible;
};

// Borrow a frozen registry for one request or graph construction. The owner
// pins its target/context for the same lifetime. Plans never retain the
// session and never re-enter selection during execution.
class SelectionSession {
  template <class Contract> class Site;
public:
  // Called on rejected plans and at retained site retirement. Must wait until
  // it is safe to destroy that plan. Synchronous hosts may pass a no-op.
  using Drain = void (*)(const Context &) noexcept;

  SelectionSession(const sdk::Registry &registry, Scope scope, Drain drain,
                   const SnapshotPublication *publication = nullptr)
      : registry_(registry), scope_(std::move(scope)), drain_(drain),
        pinned_(publication ? publication->pin() : SnapshotPublication::Pinned{}) {
    if (!registry.frozen() || scope_.environment.empty() || !drain_ ||
        (scope_.mode != ExecutionMode::Eager && scope_.mode != ExecutionMode::DeviceGraph))
      throw std::invalid_argument("invalid selection session");
  }
  std::uint64_t generation() const { return pinned_.generation; }

  template <class Contract>
  Probe probe(const Context &ctx, const typename Contract::Args &args,
              const typename Contract::Attrs &attrs, const Policy &requested = {},
              const Policy &decomposition = {}) const {
    const auto choice = baseline<Contract>(ctx, args, attrs, requested, decomposition);
    if (choice.route == Route::Product && pinned_.snapshot &&
        pinned_.snapshot->qualified<Contract>(registry_, scope_, ctx, args, attrs, requested))
      return {Route::Tuned, Support::Yes()};
    return {choice.route, registry_.can_prepare<Contract>(ctx, args, attrs, *choice.policy)};
  }

  template <class Contract>
  sdk::Plan<Contract> prepare(const Context &ctx, const typename Contract::Args &args,
                              const typename Contract::Attrs &attrs,
                              const Policy &requested = {},
                              const Policy &decomposition = {}) const {
    const auto choice = baseline<Contract>(ctx, args, attrs, requested, decomposition);
    auto plan = choice.route == Route::Product && pinned_.snapshot
        ? pinned_.snapshot->prepare<Contract>(registry_, scope_, ctx, args, attrs)
        : registry_.prepare_fixed<Contract>(ctx, args, attrs, *choice.policy);
    try {
      if (plan.workspace_size_in_bytes() > scope_.workspace_budget)
        throw std::invalid_argument("prepared plan exceeds workspace budget");
      if (scope_.mode == ExecutionMode::DeviceGraph && !plan.capture_safe())
        throw std::invalid_argument("prepared plan cannot be captured");
    } catch (...) {
      drain_(ctx);
      throw;
    }
    return plan;
  }

  // One bounded entry per consumer-owned invocation site. For eager
  // execution only: graph owners retain the prepared plan with their graph.
  // The registry, worker and stream must outlive the site. Retire it before
  // changing native contexts, on the creating worker. No tensor, workspace or allocator is cached.
  template <class Contract>
  Site<Contract> bind(const Context &ctx, const typename Contract::Args &args,
                      const typename Contract::Attrs &attrs,
                      const Policy &requested = {}, const Policy &decomposition = {}) const {
    if (scope_.mode != ExecutionMode::Eager)
      throw std::invalid_argument("graph owners must retain the prepared plan");
    return Site<Contract>(*this, ctx, args, attrs, requested, decomposition);
  }

private:
  template <class Contract> class Site {
    const sdk::Registry &registry_;
    const std::size_t generation_, epoch_;
    const std::thread::id worker_ = std::this_thread::get_id();
    const Drain drain_;
    Context owner_;
    sdk::Plan<Contract> plan_;
    bool ready_ = true;

  public:
    Site(const SelectionSession &session, const Context &ctx, const typename Contract::Args &args,
         const typename Contract::Attrs &attrs, const Policy &requested, const Policy &decomposition)
        : registry_(session.registry_), generation_(registry_.cache_generation()),
          epoch_(sdk::ContractCacheEpoch<Contract>::get()), drain_(session.drain_), owner_(ctx.device),
          plan_(session.prepare<Contract>(ctx, args, attrs, requested, decomposition)) {
      owner_.stream = ctx.stream;
    }
    Site(const Site &) = delete;
    Site &operator=(const Site &) = delete;
    ~Site() {
      if (worker_ != std::this_thread::get_id()) std::terminate();
      drain_(owner_);
    }
    const std::string &provider_id() const { return plan_.provider_id(); }

    void call(const Context &ctx, const typename Contract::Args &args) {
      if (worker_ != std::this_thread::get_id() || ctx.device != owner_.device ||
          ctx.stream != owner_.stream || !ready_ || generation_ != registry_.cache_generation() ||
          epoch_ != sdk::ContractCacheEpoch<Contract>::get())
        throw std::invalid_argument("invalid or stale execution site");
      // Reject recursion and poison the site on any exception. We cannot
      // infer from a provider exception whether work was already submitted.
      ready_ = false;
      plan_.call(ctx, args);
      ready_ = true;
    }
  };

  struct Choice {
    Route route;
    const Policy *policy;
  };

  template <class Contract>
  Choice baseline(const Context &ctx, const typename Contract::Args &args,
                  const typename Contract::Attrs &attrs, const Policy &requested,
                  const Policy &decomposition) const {
    if (!requested.provider_id.empty())
      return {Route::Explicit, &requested};
    // Only a caller-supplied, qualified recipe can extend coverage. Never
    // catch preparation or submission errors and retry another implementation.
    if (!decomposition.provider_id.empty() &&
        registry_.is_composed<Contract>(decomposition.provider_id, ctx.device.type()) &&
        !registry_.can_prepare<Contract>(ctx, args, attrs, requested))
      return {Route::Decomposition, &decomposition};
    return {Route::Product, &requested};
  }

  const sdk::Registry &registry_;
  Scope scope_;
  Drain drain_;
  SnapshotPublication::Pinned pinned_;
};

} // namespace infini::ops::experimental::tuning
