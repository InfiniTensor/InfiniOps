#pragma once

#include <infini/ops/provider_sdk.h>
#include <infini/ops/rt.h>
#include <infini/rt/execution.h>

#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace infini::ops {
namespace managed_detail {
// Keep the allocator alive independently of the queue. A submitted invocation
// can own this binding, but must never own the queue that retains it.
struct Binding {
  rt::BoundExecutionContext execution;
  Context context;

  explicit Binding(rt::BoundExecutionContext exec)
      : execution(std::move(exec)), context(execution.device()) {
    context.stream = execution.stream();
    // An escaped low-level Context must keep its borrowed allocator alive.
    auto owner = std::make_shared<rt::BoundExecutionContext>(execution);
    const auto bound = owner->borrow();
    context.acquire_workspace = detail::StreamWorkspace{
        context.device, context.stream,
        std::shared_ptr<rt::Allocator>(owner, bound.allocator), bound.generation};
  }
};

struct Use {
  rt::Storage storage;
  rt::Access mode;
};
using Uses = std::vector<Use>;

// Registration is per allocation. A read-only projection must never grant
// write access, even if another projection of that allocation is writable.
inline void remember(Uses &uses, const rt::Storage &s, rt::Access mode) {
  for (auto &u : uses) {
    if (u.storage.id() != s.id())
      continue;
    if (mode == rt::Access::ReadWrite && u.mode != mode)
      u = {s, mode};
    return;
  }
  uses.push_back({s, mode});
}

inline void order(const Uses &uses, rt::runtime::Stream stream) {
  for (const auto &u : uses)
    u.storage.record_stream(
        u.storage.device().type() == Device::Type::kCpu ? nullptr : stream,
        u.mode);
}

// Immediate calls bind in argument order without an allocation table. A
// prepared call owns its argument storage, including optional/list members.
template <bool Retain> struct Arguments {
  const Binding &binding;
  Uses *uses;

  Tensor view(const rt::Tensor &x, rt::Access mode, bool host) const {
    if (x.device() != binding.execution.device() &&
        !(host && x.device().type() == Device::Type::kCpu))
      throw std::invalid_argument("tensor belongs to a different device");
    if constexpr (Retain) {
      x.require(mode);
      remember(*uses, x.storage(), mode);
    } else {
      x.storage().record_stream(x.device().type() == Device::Type::kCpu
                                    ? nullptr
                                    : binding.execution.stream(),
                                mode);
    }
    return x.view();
  }
  Tensor read(const rt::Tensor &x, bool host) const {
    return view(x, rt::Access::ReadOnly, host);
  }
  Tensor write(rt::Tensor &x, bool host) const {
    return view(x, rt::Access::ReadWrite, host);
  }
  std::optional<Tensor> read(const rt::Tensor *x, bool host) const {
    return x ? std::optional<Tensor>(read(*x, host)) : std::nullopt;
  }
  std::optional<Tensor> write(rt::Tensor *x, bool host) const {
    return x ? std::optional<Tensor>(write(*x, host)) : std::nullopt;
  }
  std::vector<Tensor> read(const std::vector<rt::Tensor> &list,
                           bool host) const {
    std::vector<Tensor> result;
    result.reserve(list.size());
    for (auto &x : list)
      result.push_back(read(x, host));
    return result;
  }
  std::vector<Tensor> write(std::vector<rt::Tensor> &list, bool host) const {
    std::vector<Tensor> result;
    result.reserve(list.size());
    for (auto &x : list)
      result.push_back(write(x, host));
    return result;
  }
};

template <class C> struct Invocation {
  std::shared_ptr<const Binding> binding;
  Uses uses;
  typename C::Args args;
  Context context;
  std::optional<rt::Storage> workspace;
  // Destroy the native plan before any descriptors, bindings or scratch.
  sdk::Plan<C> plan;
  bool warmed = false;

  Invocation(std::shared_ptr<const Binding> b, Uses access, typename C::Args a,
             const typename C::Attrs &attrs, const Policy &policy)
      : binding(std::move(b)), uses(std::move(access)), args(std::move(a)),
        context(binding->context),
        plan(sdk::global_registry().prepare<C>(context, args, attrs, policy)) {
    auto bytes = plan.workspace_size_in_bytes();
    if (bytes) {
      workspace.emplace(binding->execution.workspace(bytes));
      context.workspace = workspace->mutable_data();
      context.workspace_size_in_bytes = bytes;
    }
    plan.validate_execution(context, args);
  }

  void order_inputs() const { order(uses, binding->execution.stream()); }
  void run() {
    warmed = false;
    plan.run(context, args);
    warmed = true;
  }
  void retain(rt::Resources &resources) const {
    for (const auto &u : uses) {
      if (u.storage.device() == context.device)
        resources.hold(u.storage);
    }
    if (workspace)
      resources.hold(*workspace);
  }
};

} // namespace managed_detail

template <class C> class ManagedPlan;

// A binding is immutable. Bind a new client when changing streams. The
// caller owns the native stream and serializes host submissions on it.
class ManagedContext {
  struct Session {
    explicit Session(rt::BoundExecutionContext exec)
        : binding(std::make_shared<managed_detail::Binding>(std::move(exec))) {}
    std::shared_ptr<const managed_detail::Binding> binding;
    std::unique_ptr<rt::CompletionQueue> queue;
  };
  std::shared_ptr<Session> session_;

public:
  using Input = const rt::Tensor &;
  using Output = rt::Tensor &;
  using OptionalInput = const rt::Tensor *;
  using OptionalOutput = rt::Tensor *;
  using InputList = const std::vector<rt::Tensor> &;
  using OutputList = std::vector<rt::Tensor> &;

  explicit ManagedContext(rt::BoundExecutionContext exec)
      : session_(std::make_shared<Session>(std::move(exec))) {}
  const rt::BoundExecutionContext &execution() const & {
    return session_->binding->execution;
  }
  const rt::BoundExecutionContext &execution() const && = delete;
  const Context &borrow() const & { return session_->binding->context; }
  const Context &borrow() const && = delete;
  rt::Tensor empty(rt::Layout layout) const {
    return execution().empty(std::move(layout));
  }
  void wait(const rt::Completion &done) const { execution().wait(done); }
  rt::CompletionQueue &queue() const & {
    auto &q = session_->queue;
    if (!q)
      q = std::make_unique<rt::CompletionQueue>(execution().borrow());
    return *q;
  }
  rt::CompletionQueue &queue() const && = delete;
  void drain() const {
    if (session_->queue)
      session_->queue->drain();
  }

  template <class C, class Build>
  void invoke(Build build, const typename C::Attrs &attrs,
              const Policy &policy) const {
    managed_detail::Arguments<false> binding{*session_->binding, nullptr};
    auto args = build(binding);
    const auto &registry = sdk::global_registry();
    if (registry.invoke_online<C>(borrow(), args, attrs, policy))
      return;
    auto plan = registry.prepare_for<C>(borrow(), args, attrs,
                                        sdk::Use::Immediate, policy);
    plan.call(borrow(), args);
  }

  template <class C, class Build>
  ManagedPlan<C> prepare(Build build, const typename C::Attrs &attrs,
                         const Policy &policy) const {
    managed_detail::Uses uses;
    managed_detail::Arguments<true> binding{*session_->binding, &uses};
    auto args = build(binding);
    auto state = std::make_shared<managed_detail::Invocation<C>>(
        session_->binding, std::move(uses), std::move(args), attrs, policy);
    return ManagedPlan<C>(*this, std::move(state));
  }
};

inline ManagedContext make_context(rt::BoundExecutionContext exec) {
  return ManagedContext(std::move(exec));
}
inline ManagedContext bind(rt::MemoryClient client) {
  return make_context(rt::ExecutionContext::on(std::move(client)));
}

#ifdef INFINI_RT_HAS_GRAPH_API
class ManagedGraph;
template <class... C> ManagedGraph capture(ManagedPlan<C> &&...plans);
#endif

template <class C> class ManagedPlan {
  using State = managed_detail::Invocation<C>;
  ManagedContext owner_;
  std::shared_ptr<State> state_;
  friend class ManagedContext;
#ifdef INFINI_RT_HAS_GRAPH_API
  template <class... T> friend ManagedGraph capture(ManagedPlan<T> &&...plans);
#endif
  ManagedPlan(ManagedContext owner, std::shared_ptr<State> state)
      : owner_(std::move(owner)), state_(std::move(state)) {}
  State &state() const {
    if (!state_)
      throw std::logic_error("consumed managed plan");
    return *state_;
  }

public:
  ManagedPlan(const ManagedPlan &) = delete;
  ManagedPlan(ManagedPlan &&) noexcept = default;
  const std::string &provider_id() const { return state().plan.provider_id(); }
  std::size_t workspace_size_in_bytes() const {
    return state().context.workspace_size_in_bytes;
  }
  bool capture_safe() const {
    return state().warmed && state().plan.capture_safe();
  }

  // No queue or event on ordinary stream-ordered submissions.
  void run() {
    state().order_inputs();
    state().run();
  }
  void submit() {
    auto keep = retain_submission();
    owner_.queue().submit(std::move(keep), [this] { state().run(); });
  }
  [[nodiscard]] rt::Completion submit_async() {
    auto keep = retain_submission();
    return owner_.queue().submit_async(std::move(keep),
                                       [this] { state().run(); });
  }

private:
  rt::Resources retain_submission() {
    rt::Resources keep;
    state().retain(keep);
    keep.hold(state_);
    state().order_inputs();
    return keep;
  }
};

#ifdef INFINI_RT_HAS_GRAPH_API
class ManagedGraph {
  ManagedContext owner_;
  managed_detail::Uses uses_;
  rt::CapturedGraph graph_;
  template <class... C> friend ManagedGraph capture(ManagedPlan<C> &&...plans);
  template <class Record>
  ManagedGraph(ManagedContext owner, managed_detail::Uses uses,
               rt::Resources keep, Record record)
      : owner_(std::move(owner)), uses_(std::move(uses)),
        graph_(rt::CapturedGraph::capture(owner_.execution().borrow(),
                                          std::move(keep), record)) {}

public:
  void launch() {
    managed_detail::order(uses_, owner_.execution().stream());
    graph_.launch(owner_.execution().borrow());
  }
  [[nodiscard]] rt::Completion launch_async() {
    managed_detail::order(uses_, owner_.execution().stream());
    return graph_.launch_async(owner_.execution().borrow());
  }
  [[nodiscard]] rt::Completion release_async() {
    auto done = graph_.release_async(owner_.queue());
    uses_.clear();
    return done;
  }
};

// Consume warmed, fixed-address plans. No implicit warm-up: a second eager
// execution could have side effects. The graph owns all plans through
// retirement.
template <class... C> ManagedGraph capture(ManagedPlan<C> &&...plans) {
  static_assert(sizeof...(C) > 0);
  auto &first = std::get<0>(std::tie(plans...));
  first.state();
  auto owner = first.owner_;
  const auto ctx = owner.execution().borrow();
  if (!rt::capabilities(ctx.device).graph)
    throw std::invalid_argument("device graph unavailable");
  managed_detail::Uses uses;
  rt::Resources keep;
  std::set<const void *> seen;
  auto check = [&](auto &p) {
    auto &s = p.state();
    if (!seen.insert(&s).second ||
        s.binding->execution.borrow().generation != ctx.generation ||
        !p.capture_safe())
      throw std::invalid_argument(
          "capture requires warmed plans on one binding");
    s.plan.validate_execution(s.context, s.args);
    for (auto &u : s.uses)
      managed_detail::remember(uses, u.storage, u.mode);
    s.retain(keep);
    keep.hold(p.state_);
  };
  (check(plans), ...);
  managed_detail::order(uses, ctx.stream);
  auto states = std::make_tuple(std::move(plans.state_)...);
  // From this point only fixed workspace is legal. Never silently lease
  // eager scratch whose owner would disappear before graph replay.
  std::apply(
      [](auto &...s) {
        auto deny = [](std::size_t) -> WorkspaceLease {
          throw std::logic_error("dynamic scratch during graph capture");
        };
        ((s->context.acquire_workspace = deny), ...);
      },
      states);
  return ManagedGraph(std::move(owner), std::move(uses), std::move(keep), [&] {
    std::apply([](auto &...s) { (s->run(), ...); }, states);
  });
}
#endif
} // namespace infini::ops
