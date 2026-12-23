#pragma once
#include <infini/ops/experimental/tuning_snapshot.h>
#include <memory>
#include <thread>
#include <vector>

namespace infini::ops::experimental::tuning {

// A prepared replacement for a consumer that already owns the product route.
// Idle recycling requires an explicit package guarantee: the kernel contains
// only immutable launch parameters, and owns no stream, address or async state.
// Live owners (including retained graphs) never loan their Plan to another site.
template <class Contract> class PreparedChoice {
  using Args = typename Contract::Args;
  using Attrs = typename Contract::Attrs;
  struct Entry {
    std::shared_ptr<const int> registry;
    std::size_t generation, epoch;
    decltype(Context::stream) stream;
    Device device;
    Scope scope;
    char intent;
    std::string aliases;
    sdk::Plan<Contract> plan;
  };
  struct Idle {
    static constexpr std::size_t capacity = 128;
    std::vector<std::unique_ptr<Entry>> entries;
    Idle() { entries.reserve(capacity); }
  };
  std::unique_ptr<Entry> entry_;
  std::weak_ptr<Idle> owner_;
  std::thread::id worker_;
  mutable bool reusable_ = false;

  void submit_checked(const Context &ctx, const Args &args, const Attrs &attrs) {
    try {
      entry_->plan.kernel_->execute(ctx, args, attrs);
    } catch (...) {
      reusable_ = false;
      throw;
    }
  }

public:
  PreparedChoice() = default;
  PreparedChoice(const PreparedChoice &) = delete;
  PreparedChoice &operator=(const PreparedChoice &) = delete;
  ~PreparedChoice() {
    if (!entry_ || !reusable_ || worker_ != std::this_thread::get_id()) return;
    if (auto idle = owner_.lock()) {
      auto &entries = idle->entries;
      std::unique_ptr<Entry> retired;
      if (entries.size() == Idle::capacity) {
        retired = std::move(entries.front());
        entries.erase(entries.begin());
      }
      entries.emplace_back(std::move(entry_));
    }
  }

  enum class Result { Miss, Prepared, Reused };
  Result bind(const sdk::Registry &registry, const Context &ctx, const Args &args,
              const Attrs &attrs, const Scope &scope, const std::string &id,
              bool recycle = false, char intent = 0,
              const std::string &aliases = {}, bool allow_limited = false) {
    if (entry_) throw std::logic_error("already bound");
    reusable_ = false;
    owner_.reset();
    if (scope.environment.empty() || scope.workspace_budget ||
        (scope.mode != ExecutionMode::Eager && scope.mode != ExecutionMode::DeviceGraph) ||
        id.empty()) return Result::Miss;
    const auto generation = registry.cache_generation();
    const auto epoch = sdk::ContractCacheEpoch<Contract>::get();
    if (recycle) {
      static thread_local auto idle = std::make_shared<Idle>();
      worker_ = std::this_thread::get_id();
      owner_ = idle;
      reusable_ = true;
      auto &entries = idle->entries;
      std::vector<std::unique_ptr<Entry>> retired;
      for (std::size_t i = entries.size(); i > 0; --i) {
        const auto &e = *entries[i-1];
        if (e.registry != registry.cache_identity()) continue;
        if (e.generation != generation || e.epoch != epoch) {
          std::swap(entries[i-1], entries.back());
          retired.emplace_back(std::move(entries.back()));
          entries.pop_back();
          continue;
        }
        if (e.stream != ctx.stream || e.device != ctx.device || !(e.scope == scope) ||
            e.intent != intent || e.aliases != aliases ||
            e.plan.provider_id() != id || !(e.plan.strict_->attrs == attrs) ||
            !sdk::MetadataMatches<Contract>::get(args, e.plan.strict_->metadata)) continue;
        // Detach before calling provider code, which may reenter the registry.
        auto lease = std::move(entries[i-1]);
        std::swap(entries[i-1], entries.back());
        entries.pop_back();
        if (!registry.can_replace<Contract>(ctx, args, attrs, Policy{id}, allow_limited))
          return Result::Miss;
        entry_ = std::move(lease);
        return Result::Reused;
      }
    }
    typename sdk::Registry::Preference<Contract> preference(ctx.device, Policy{id});
    auto plan = registry.try_prepare_preferred<Contract>(ctx, args, attrs,
        [&](const auto &) { return &preference; }, allow_limited);
    if (!plan) return Result::Miss;
    if (plan->provider_id() != id)
      throw std::logic_error("tuning provider broke its qualification");
    if (plan->workspace_size_in_bytes() ||
        (scope.mode == ExecutionMode::DeviceGraph && !plan->capture_safe()))
      return Result::Miss;
    // Aliasing partitions decisions and idle leases. A live Plan is already
    // bound to an implementation. Its combined baseline + candidate supports
    // guard checks every new address, including legal changes in aliasing.
    entry_.reset(new Entry{registry.cache_identity(), generation, epoch, ctx.stream, ctx.device,
                           scope, intent, aliases, std::move(*plan)});
    return Result::Prepared;
  }

  // The public Plan remains the sole owner. A recyclable kernel returns its
  // idle lease only after the last owner (including a captured graph) retires.
  // Transfer the original guard to the outer plan, so validation runs once.
  static sdk::Plan<Contract> release(std::unique_ptr<PreparedChoice> choice,
                                     const Context &ctx) {
    if (!choice || !choice->entry_) throw std::logic_error("unbound choice");
    if (ctx.device != choice->entry_->device || ctx.stream != choice->entry_->stream)
      throw std::invalid_argument("choice context changed");
    auto &plan = choice->entry_->plan;
    if (!choice->reusable_) return std::move(plan);
    struct Lease final : sdk::Kernel<Contract> {
      std::unique_ptr<PreparedChoice> owner;
      explicit Lease(std::unique_ptr<PreparedChoice> value) : owner(std::move(value)) {}
      bool capture_safe() const override { return owner->entry_->plan.capture_safe(); }
      Support binding_support(const Context &ctx) const override {
        return owner->entry_->plan.kernel_->binding_support(ctx);
      }
      void execute(const Context &context, const Args &args, const Attrs &attrs) override {
        owner->submit_checked(context, args, attrs);
      }
    };
    auto kernel = std::make_unique<Lease>(std::move(choice));
    return sdk::Plan<Contract>(plan.provider_, std::move(kernel), ctx,
                               typename sdk::Plan<Contract>::StrictState(*plan.strict_));
  }

  explicit operator bool() const { return bool(entry_); }

  // A false result means no submission has started. An exception propagates
  // to the caller and excludes this lease from future recycling.
  bool run(const Context &ctx, const Args &args, const Attrs &attrs) const {
    if (!entry_) return false;
    try {
      return entry_->plan.run_if_supported(ctx, args, attrs);
    } catch (...) {
      reusable_ = false;
      throw;
    }
  }
};
} // namespace infini::ops::experimental::tuning
