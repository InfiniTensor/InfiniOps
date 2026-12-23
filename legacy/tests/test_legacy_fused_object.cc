// Qualified legacy Fused storage mechanism; no performance qualification.
// Uses the locked CPU RMS implementation and an independent host oracle.
#include "native/cpu/ops/rms_norm/rms_norm.h"
#include "../tuning/profile.h"
#include <infini/ops/contracts/rms_norm.h>
#include <array>
#include <cmath>
#include <cstdlib>
#include <infini/ops.h>
#include <iostream>
#include <new>
#include <typeinfo>

using namespace infini::ops;
using C = compat::RmsNormOverload0;
using S = compat::RmsNormOverload1;
using Family = C::ExecutionFamily;
void require(bool v, const char *message) {
  if (!v)
    throw std::runtime_error(message);
}
template <class F> void rejects(F &&f, const char *text) {
  try {
    f();
  } catch (const std::exception &e) {
    if (std::string(e.what()) != text)
      throw std::runtime_error(std::string("unexpected exception: ") +
                               e.what() + " expected: " + text);
    return;
  }
  throw std::runtime_error("expected rejection");
}
struct Stats {
  int queries = 0, ctors = 0, clones = 0, destroyed = 0;
  int factories = 0, prepares = 0, executes = 0, handles = 0;
  bool module_live = false, valid_lifetime = true, ctor_throw = false;
  bool workspace_throw = false;
  bool allow = true, factory_throw = false, factory_null = false;
  bool query_throw = false;
  const void *native = nullptr;
  const Config *constructor_config = nullptr;
  std::size_t workspace = 0;
  std::array<int, 128> events{};
  int size = 0;
  void event(int e) {
    if (size < int(events.size()))
      events[size++] = e;
  }
};
struct QueryError : std::invalid_argument {
  QueryError() : std::invalid_argument("query sentinel") {}
};
Stats *current = nullptr;
enum { NativeEnd = 1, ConfigEnd = 2, HandleEnd = 3, ModuleEnd = 4 };
struct Module {
  Stats *s;
  explicit Module(Stats &s) : s(&s) { s.module_live = true; }
  ~Module() {
    s->event(ModuleEnd);
    s->module_live = false;
  }
};
struct TraceConfig : Config {
  Stats *s;
  bool saved = false, fail = false, null = false;
  std::unique_ptr<sdk::Registry> *destroy_registry = nullptr;
  explicit TraceConfig(Stats &s) : s(&s) { set_implementation_index(0); }
  ~TraceConfig() override {
    if (saved) {
      s->valid_lifetime &= s->module_live;
      s->event(ConfigEnd);
    }
  }
  std::unique_ptr<Config> Clone() const override {
    ++s->clones;
    if (destroy_registry)
      destroy_registry->reset();
    if (fail)
      throw std::runtime_error("clone sentinel");
    if (null)
      return {};
    auto p = std::make_unique<TraceConfig>(*this);
    p->saved = true;
    return p;
  }
};
struct TraceHandle : Handle {
  Stats *s;
  bool saved = false;
  explicit TraceHandle(Stats &s) : s(&s) {}
  ~TraceHandle() override {
    if (saved) {
      s->valid_lifetime &= s->module_live;
      s->event(HandleEnd);
    }
  }
  std::unique_ptr<Handle> Clone() const override {
    ++s->handles;
    auto p = std::make_unique<TraceHandle>(*this);
    p->saved = true;
    return p;
  }
};
class Native final : public Operator<RmsNorm, Device::Type::kCpu> {
  using Base = Operator<RmsNorm, Device::Type::kCpu>;
  Stats *s_;

public:
  Native(const Config &cfg, Tensor input, Tensor weight, float eps, Tensor out)
      : Base(input, weight, eps, out), s_(current) {
    ++s_->ctors;
    s_->native = this;
    s_->constructor_config = &cfg;
    require(s_->module_live, "module dead at constructor");
    if (s_->ctor_throw)
      throw std::runtime_error("constructor sentinel");
  }
  Native(const Config &cfg, Tensor input, Tensor weight, Tensor out)
      : Native(cfg, input, weight, 1e-6f, out) {}
  Native(const Native &) = delete;
  Native(Native &&) = delete;
  ~Native() override {
    ++s_->destroyed;
    s_->valid_lifetime &= s_->module_live && s_->native == this;
    s_->event(NativeEnd);
  }
  std::size_t workspace_size_in_bytes() const override {
    if (s_->workspace_throw)
      throw std::runtime_error("state budget sentinel");
    return s_->workspace;
  }
  void operator()(Tensor input, Tensor weight, float eps,
                  Tensor out) const override {
    require(s_->module_live && s_->native == this,
            "native address/anchor invalid");
    ++s_->executes;
    Base::operator()(input, weight, eps, out); // exact original CPU RMS body
  }
};
using Fused = compat::FusedOperator<RmsNorm, Native, C>;
static_assert(!std::is_move_constructible_v<Fused> &&
              !std::is_copy_constructible_v<Fused>);
struct WrongOwnerFactory {
  std::unique_ptr<Operator<Add>>
  operator()(std::shared_ptr<const sdk::ProviderBase>, const Context &,
             const C::Args &, const C::Attrs &) const;
};
static_assert(!std::is_constructible_v<
                  compat::LegacyOwnerFactory<C>::Create,
                  WrongOwnerFactory>,
              "wrong family owner must fail at compile time");

template <class Contract>
void add(sdk::Registry &registry, Stats &s, std::shared_ptr<Module> module,
         bool pinned = true, bool factory = true, std::size_t slot = 0,
         bool qualified_kernel = true) {
  sdk::Provider<Contract> p;
  p.id = std::string(Contract::key) + ":" + std::to_string(slot);
  p.contract_hash = Contract::hash;
  p.supports = [module, &s](const Context &, const auto &, const auto &) {
    ++s.queries;
    if (s.query_throw)
      throw QueryError();
    return s.allow ? Support::Yes() : Support::No("not allowed");
  };
  p.prepare = [module, &s, slot, qualified_kernel](
                  const Context &ctx, const auto &args,
                  const auto &attrs) -> std::unique_ptr<sdk::Kernel<Contract>> {
    ++s.prepares;
    if (!qualified_kernel)
      return std::make_unique<
          compat::ImportedKernel<RmsNorm, Native, Contract, false>>(
          ctx, args, attrs, slot);
    return std::make_unique<
        compat::ImportedKernel<RmsNorm, Native, Contract, true>>(ctx, args,
                                                                 attrs, slot);
  };
  auto id = p.id;
  registry.add<Contract>(std::move(p));
  if (factory) {
    compat::LegacyRegistry::add_owned_route<Contract>(
        registry, "RmsNorm", Device::Type::kCpu, slot, id, pinned,
        [module, &s,
         slot](auto anchor, const Context &ctx, const auto &args,
               const auto &attrs) -> std::unique_ptr<Operator<RmsNorm>> {
      ++s.factories;
      if (s.factory_throw)
        throw std::runtime_error("factory sentinel");
      if (s.factory_null)
        return {};
      return std::make_unique<compat::FusedOperator<RmsNorm, Native, Contract>>(
          std::move(anchor), ctx, args, attrs, slot);
        });
  } else {
    compat::LegacyRegistry::add_route(registry, "RmsNorm", Contract::key,
                                      Device::Type::kCpu, slot, id, pinned);
  }
}
std::unique_ptr<sdk::Registry> registry(Stats &s, bool factory = true,
                                        bool mixed = false) {
  auto r = std::make_unique<sdk::Registry>();
  auto m = std::make_shared<Module>(s);
  add<C>(*r, s, m, true, factory);
  add<S>(*r, s, m, true, factory);
  if (mixed)
    add<C>(*r, s, m, false, true, 1);
  r->freeze();
  return r;
}
struct Inputs {
  std::array<float, 64> x{}, w{}, y{};
  Tensor input, weight, out;
  float eps = 0.125f;
  Inputs()
      : input(x.data(), {1, 64}, DataType::kFloat32,
              Device(Device::Type::kCpu)),
        weight(w.data(), {64}, DataType::kFloat32, Device(Device::Type::kCpu)),
        out(y.data(), {1, 64}, DataType::kFloat32, Device(Device::Type::kCpu)) {
    for (int i = 0; i < 64; ++i) {
      x[i] = float(i % 9 - 4) / 5;
      w[i] = 0.5f + float(i % 7) / 8;
      y[i] = -999;
    }
  }
  C::Args full() { return {input, weight, eps, out}; }
  S::Args short_args() { return {input, weight, out}; }
  void check(float expected_eps) {
    double sum = 0;
    for (float v : x)
      sum += double(v) * v;
    for (int i = 0; i < 64; ++i)
      require(std::abs(y[i] -
                       x[i] * w[i] / std::sqrt(sum / 64 + expected_eps)) < 2e-6,
              "independent RMS oracle mismatch");
  }
};

namespace {
const sdk::Registry *selected_registry = nullptr;
struct RegistryScope {
  const sdk::Registry *previous;
  explicit RegistryScope(const sdk::Registry &registry)
      : previous(std::exchange(selected_registry, &registry)) {}
  ~RegistryScope() { selected_registry = previous; }
};
template <class Contract>
std::unique_ptr<Operator<RmsNorm>> make(const sdk::Registry &registry,
                                        const Config &config,
                                        const typename Contract::Args &args) {
  RegistryScope scope(registry);
  return compat::make<RmsNorm, Contract>(config, args);
}
} // namespace

// Count actual constructors and write the typed instance number to the output.
// Neither the Call cache nor two live Make owners may share a mutable kernel.
struct ProjectionProbe final : Operator<RmsNorm, Device::Type::kCpu> {
  using Base = Operator<RmsNorm, Device::Type::kCpu>;
  inline static int originals = 0, alternatives = 0, bindings = 0;
  ProjectionProbe(Tensor x, Tensor w, float eps, Tensor y) : Base(x, w, eps, y) {
    ++originals;
  }
};
namespace infini::ops::compat {
template <> struct ProjectedRoute<ProjectionProbe, RmsNormOverload0> {
  static constexpr bool available = true;
  using View = contracts::RmsNorm;
  ProjectedPlan<View> route;
  void bind(const Context &ctx, const C::Args &args, Preparation purpose,
            bool graph, std::size_t, const Config &) {
    ++ProjectionProbe::bindings;
    const auto &[x, w, eps, y] = args;
    route.bind(ctx, {x, w, y}, {eps}, purpose, graph);
  }
  void disable() noexcept { route.disable(); }
  bool submit(const Context &ctx, const C::Args &args) const {
    const auto &[x, w, eps, y] = args;
    return route && route.run(ctx, {x, w, y}, {eps});
  }
};
} // namespace infini::ops::compat

void projected_construction_counts() {
  using Probe = ProjectionProbe;
  using View = contracts::RmsNorm;
  struct Marker final : sdk::Kernel<View> {
    int serial = ++Probe::alternatives;
    void execute(const Context &, const View::Args &args, const View::Attrs &) override {
      *static_cast<float *>(const_cast<void *>(args.out.data())) = float(serial);
    }
  };
  constexpr auto cpu = Device::Type::kCpu;
  sdk::Registry reg;
  compat::add_overload<RmsNorm, Probe, C>(reg, "RmsNorm", "test.original", cpu,
                                        0, compat::legacy_fused_object);
  reg.add<View>({"test.marker", View::hash,
                 [](const auto &, const auto &, const auto &) { return Support::Yes(); },
                 [](const auto &, const auto &, const auto &) { return std::make_unique<Marker>(); },
                 cpu});
  reg.set_default<View>(cpu, "test.marker");
  reg.install_selector<View>(cpu, [](const sdk::Registry &r, const Context &ctx,
                                   const View::Args &args, const View::Attrs &attrs,
                                   sdk::Use, std::optional<bool>) {
    return r.prepare_fixed<View>(ctx, args, attrs);
  });
  reg.freeze();
  RegistryScope scope(reg);
  Inputs in, rebound;
  const auto cfg = Config::ProductDefault(0);
  auto counts = [](int originals, int alternatives) {
    require(Probe::originals == originals && Probe::alternatives == alternatives &&
                Probe::bindings == alternatives, "unexpected projection construction count");
  };
  require(RmsNorm::CanMake(cfg, in.input, in.weight, in.eps, in.out), "probe rejected");
  counts(0, 0);
  for (auto *p : {&in, &rebound}) {
    RmsNorm::Call(Handle{}, cfg, p->input, p->weight, p->eps, p->out);
    counts(1, 1);
    require(p->y[0] == 1, "Call failed to rebind the cached projection");
  }
  auto a = RmsNorm::Make(cfg, in.input, in.weight, in.eps, in.out);
  auto b = RmsNorm::Make(cfg, in.input, in.weight, in.eps, in.out);
  counts(3, 3);
  (*b)(Handle{}, in.input, in.weight, in.eps, in.out);
  require(in.y[0] == 3, "second Make lost its projection");
  (*a)(Handle{}, in.input, in.weight, in.eps, in.out);
  require(in.y[0] == 2, "first Make lost its projection");
  auto pinned = cfg;
  pinned.set_implementation_index(0);
  RmsNorm::Call(Handle{}, pinned, in.input, in.weight, in.eps, in.out);
  counts(4, 3);
  in.check(in.eps);
  // A value-initialized configuration and a pinned zero slot share the same
  // numeric index, never the same prepared selection.
  RmsNorm::Call(Handle{}, Config{}, in.input, in.weight, in.eps, in.out);
  counts(5, 4);
  require(in.y[0] == 4, "unset configuration did not select a qualified alternative");
  RmsNorm::Call(Handle{}, pinned, in.input, in.weight, in.eps, in.out);
  in.check(in.eps);
  auto implicit = RmsNorm::Make(Config{}, in.input, in.weight, in.eps, in.out);
  (*implicit)(Handle{}, in.input, in.weight, in.eps, in.out);
  require(in.y[0] == 5, "implicit Make lost its projection");
  RmsNorm::clear_cache();
  sdk::Registry disabled;
  compat::add_overload<RmsNorm, Probe, C>(disabled, "RmsNorm", "test.original", cpu,
                                        0, compat::legacy_fused_object);
  disabled.freeze();
  RegistryScope disabled_scope(disabled);
  auto original = RmsNorm::Make(cfg, in.input, in.weight, in.eps, in.out);
  (*original)(Handle{}, in.input, in.weight, in.eps, in.out);
  counts(7, 5);
  in.check(in.eps);
}

void lifecycle(bool consumed) {
  Stats s;
  current = &s;
  Inputs in;
  auto r = registry(s);
  TraceConfig cfg(s);
  TraceHandle handle(s);
  auto op = make<C>(*r, cfg, in.full());
  require(s.queries == 1 && s.ctors == 1 && s.clones == 1 && s.factories == 1 &&
              !s.prepares,
          "fused construction order/count");
  require(s.constructor_config == &cfg,
          "native constructor observed Clone instead of source");
  require(dynamic_cast<compat::StoredPlan<C> *>(&op->prepared_state()) ==
              nullptr,
          "fused object exposes strict Plan");
  op->set_handle(handle);
  if (consumed) {
    const auto &c = *op;
    c(in.input, in.weight, in.eps, in.out);
    in.check(in.eps);
  }
  r.reset();
  require(s.module_live, "registry owned fused module lifetime");
  op.reset();
  require(!s.module_live && s.valid_lifetime &&
              s.events[s.size - 1] == ModuleEnd,
          "module destroyed before owners");
  require(s.destroyed == 1 && s.clones == 1 && s.handles == 1,
          "duplicate owner/destruction");
  require(s.size == 4 && s.events[0] == NativeEnd && s.events[1] == ConfigEnd &&
              s.events[2] == HandleEnd,
          "native/config/handle/module destruction order");
}
void math_and_setters() {
  Stats s;
  current = &s;
  Inputs in;
  auto r = registry(s);
  TraceConfig cfg(s);
  auto op = make<C>(*r, cfg, in.full());
  const auto address = s.native;
  const auto &c = *op;
  float live = 0.75f;
  c(in.input, in.weight, live, in.out);
  in.check(live);
  c(in.input, in.weight, in.out);
  in.check(in.eps);
  TraceConfig replacement(s);
  op->set_config(replacement);
  require(s.events[0] == ConfigEnd, "setter did not immediately retire Config");
  replacement.fail = true;
  rejects([&] { op->set_config(replacement); }, "clone sentinel");
  c(in.input, in.weight, in.out);
  in.check(in.eps);
  replacement.fail = false;
  replacement.null = true;
  op->set_config(replacement);
  c(in.input, in.weight, in.out);
  in.check(in.eps);
  Context wrong(Device(Device::Type::kCpu, 1));
  Family::Args args(std::in_place_index<0>, in.full());
  rejects([&] { op->prepared_execution().run_binding(wrong, args, {}); },
          "execution binding differs from prepared device");
  Inputs rebound;
  rebound.x[0] = 8;
  c(rebound.input, rebound.weight, live, rebound.out);
  rebound.check(live);
  require(s.native == address, "native moved after address rebind");
  op.reset();
  auto short_op = make<S>(*r, cfg, in.short_args());
  const auto &short_const = *short_op;
  short_const(in.input, in.weight, in.out);
  in.check(1e-6f);
  short_const(in.input, in.weight, live, in.out);
  in.check(live);
}
void failures_and_fallbacks() {
  {
    Stats s;
    current = &s;
    Inputs in;
    auto r = registry(s);
    TraceConfig cfg(s);
    cfg.fail = true;
    rejects([&] { make<C>(*r, cfg, in.full()); }, "clone sentinel");
    require(s.ctors == 1 && s.clones == 1 && s.destroyed == 1 &&
                s.prepares == 0,
            "Clone unwind/retry");
  }
  {
    Stats s;
    current = &s;
    Inputs in;
    auto r = registry(s);
    TraceConfig cfg(s);
    s.ctor_throw = true;
    rejects([&] { make<C>(*r, cfg, in.full()); }, "constructor sentinel");
    require(s.ctors == 1 && s.clones == 0 && s.destroyed == 0 &&
                s.prepares == 0,
            "Ctor unwind/retry");
  }
  for (bool null_result : {false, true}) {
    Stats s;
    current = &s;
    Inputs in;
    auto r = registry(s);
    TraceConfig cfg(s);
    s.factory_throw = !null_result;
    s.factory_null = null_result;
    rejects([&] { make<C>(*r, cfg, in.full()); },
            null_result ? "provider returned a null legacy object"
                        : "factory sentinel");
    require(s.queries == 1 && s.factories == 1 && s.prepares == 0 &&
                s.ctors == 0,
            "factory failure reran prepare/selection");
  }
  for (int mode = 0; mode < 3; ++mode) {
    Stats s;
    current = &s;
    Inputs in;
    auto r = registry(s, mode == 1, mode == 1);
    TraceConfig cfg(s);
    if (mode == 1)
      cfg.set_implementation_index(Config::kAutomaticImplementation);
    auto op = make<C>(*r, cfg, in.full());
    auto *stored = dynamic_cast<compat::StoredPlan<C> *>(&op->prepared_state());
    require(stored && s.factories == 0 && s.prepares == 1 && s.queries == 1,
            "no-factory/mixed-owning/explicit fallback failed");
    // Mixed owning selection keeps a full strict Plan. Qualified borrowed
    // OFF/no-factory paths keep the existing object-only Plan and reject
    // strict execution; they must not recreate a redundant snapshot.
    Context ctx(Device(Device::Type::kCpu));
    try {
      stored->plan.run(ctx, in.full());
    } catch (const std::invalid_argument &e) {
      require(std::string(e.what()) ==
                  "prepared plan has no strict execution snapshot",
              "fallback lost strict state");
    }
    Tensor changed(in.x.data(), {2, 32}, DataType::kFloat32, ctx.device);
    C::Args changed_args{changed, in.weight, in.eps, in.out};
    rejects([&] { stored->plan.run(ctx, changed_args); },
            mode == 1 ? "prepared tensor metadata changed"
                      : "prepared plan has no strict execution snapshot");
  }
  {
    Stats s;
    current = &s;
    Inputs in;
    auto r = registry(s);
    Config cfg;
    cfg.set_implementation_index(0);
    auto op = make<C>(*r, cfg, in.full());
    s.allow = false;
    rejects(
        [&] { make<C>(*r, cfg, in.full()); },
        "requested operator implementation does not support these parameters");
    require(s.queries == 2 && s.ctors == 1, "automatic winner/support cached");
  }
}
void temporary_lifetime_and_resources() {
  Stats s;
  current = &s;
  auto r = registry(s);
  std::unique_ptr<Operator<RmsNorm>> op;
  {
    auto temporary = std::make_unique<Inputs>();
    TraceConfig source(s);
    op = make<C>(*r, source, temporary->full());
  }
  r.reset();
  Inputs live;
  live.x[0] = 8;
  const auto &c = *op;
  c(live.input, live.weight, live.eps, live.out);
  live.check(live.eps);
  op.reset();
  require(s.valid_lifetime && !s.module_live,
          "temporary source escaped into Fused");
  Stats ws;
  current = &ws;
  auto rw = registry(ws);
  ws.workspace = 32;
  Config config;
  config.set_implementation_index(0);
  auto wop = make<C>(*rw, config, live.full());
  Family::Args args(std::in_place_index<0>, live.full());
  Context ctx(Device(Device::Type::kCpu));
  rejects([&] { wop->prepared_execution().run_binding(ctx, args, {}); },
          "missing or undersized plan workspace");
  std::array<char, 32> storage{};
  ctx.workspace = storage.data();
  ctx.workspace_size_in_bytes = 31;
  rejects([&] { wop->prepared_execution().run_binding(ctx, args, {}); },
          "missing or undersized plan workspace");
  ctx.workspace_size_in_bytes = 32;
  wop->prepared_execution().run_binding(ctx, args, {});
  live.check(live.eps);
}
void ordinary_and_partial_anchor() {
  {
    Stats s;
    current = &s;
    Inputs in;
    sdk::Registry r;
    auto module = std::make_shared<Module>(s);
    add<C>(r, s, module, false, true, 0, false);
    module.reset();
    r.freeze();
    Config cfg;
    cfg.set_implementation_index(0);
    auto op = make<C>(r, cfg, in.full());
    require(!s.factories && s.prepares == 1 && s.queries == 1,
            "ordinary route was fused");
    auto *stored = dynamic_cast<compat::StoredPlan<C> *>(&op->prepared_state());
    require(stored && !stored->has_binding(),
            "ordinary kernel was granted a family");
    Context ctx(Device(Device::Type::kCpu));
    stored->plan.run(ctx, in.full());
    in.check(in.eps);
    Tensor changed(in.x.data(), {2, 32}, DataType::kFloat32, ctx.device);
    C::Args changed_args{changed, in.weight, in.eps, in.out};
    rejects([&] { stored->plan.run(ctx, changed_args); },
            "prepared tensor metadata changed");
  }
  {
    Stats s;
    current = &s;
    Inputs in;
    auto r = registry(s);
    TraceConfig cfg(s);
    cfg.destroy_registry = &r;
    cfg.fail = true;
    rejects([&] { make<C>(*r, cfg, in.full()); }, "clone sentinel");
    require(!r && !s.module_live && s.valid_lifetime && s.size == 2 &&
                s.events[0] == NativeEnd && s.events[1] == ModuleEnd,
            "partial construction released module before native unwind");
  }
}
struct MoveMetadata {
  C::Metadata value;
  inline static int moves = 0;
  inline static bool fail = false;
  explicit MoveMetadata(C::Metadata x) : value(std::move(x)) {}
  MoveMetadata(const MoveMetadata &) = default;
  MoveMetadata(MoveMetadata &&other) : value(std::move(other.value)) {
    ++moves;
    if (fail)
      throw std::runtime_error("metadata move sentinel");
  }
  bool operator==(const MoveMetadata &other) const {
    return value == other.value;
  }
};
struct MoveContract : C {
  using Metadata = MoveMetadata;
  static Metadata metadata(const Args &args) {
    return Metadata(C::metadata(args));
  }
};
void fallback_move_count() {
  Stats s;
  current = &s;
  Inputs in;
  sdk::Registry r;
  auto m = std::make_shared<Module>(s);
  add<MoveContract>(r, s, m, false, false);
  m.reset();
  r.freeze();
  Config cfg;
  cfg.set_implementation_index(0);
  Context ctx(Device(Device::Type::kCpu));
  int baseline;
  {
    compat::SelectionConfiguration selection(cfg, true);
    MoveMetadata::moves = 0;
    auto op = std::make_unique<compat::StoredOperator<RmsNorm, MoveContract>>(
        compat::LegacyRegistry::prepare<MoveContract>(r, ctx, in.full(), selection.attrs(), 0));
    baseline = MoveMetadata::moves;
  }
  MoveMetadata::moves = 0;
  {
    auto op = make<MoveContract>(r, cfg, in.full());
    require(MoveMetadata::moves == baseline,
            "factory fallback changed Metadata move count");
  }
  MoveMetadata::fail = true;
  const int destroyed = s.destroyed;
  rejects([&] { make<MoveContract>(r, cfg, in.full()); },
          "metadata move sentinel");
  MoveMetadata::fail = false;
  require(s.destroyed == destroyed + 1 && s.valid_lifetime,
          "fallback move failure leaked native/anchor");
  std::cout << "FALLBACK_METADATA_MOVES baseline=" << baseline
            << " fused-fallback=" << baseline << "\n";
}
void state_failure_after_clone() {
  Stats s;
  current = &s;
  Inputs in;
  auto r = registry(s);
  TraceConfig cfg(s);
  cfg.destroy_registry = &r;
  s.workspace_throw = true;
  rejects([&] { make<C>(*r, cfg, in.full()); }, "state budget sentinel");
  require(s.ctors == 1 && s.clones == 1 && s.destroyed == 1 &&
              s.valid_lifetime && !s.module_live,
          "post-Clone state constructor unwind");
  require(s.size == 3 && s.events[0] == NativeEnd && s.events[1] == ConfigEnd &&
              s.events[2] == ModuleEnd,
          "partial state destruction order");
}
void selection_failures_before_clone() {
  Stats s;
  current = &s;
  Inputs in;
  sdk::Registry empty;
  empty.freeze();
  TraceConfig cfg(s);
  rejects([&] { make<C>(empty, cfg, in.full()); },
          "requested operator implementation is not active");
  cfg.set_implementation_index(Config::kAutomaticImplementation);
  rejects([&] { make<C>(empty, cfg, in.full()); },
          "no active operator implementation supports these parameters");
  require(s.clones == 0 && s.ctors == 0,
          "absent route cloned before selection error");
}

namespace resource_review {
struct Expected {
  void *stream = nullptr, *workspace = nullptr;
  std::size_t size = 0;
  void *saved_stream = nullptr, *saved_workspace = nullptr;
  std::size_t saved_size = 0;
  bool saved = false;
  int calls = 0, clones = 0;
} expected;
struct H final : Handle {
  bool fail = false, empty = false;
  std::shared_ptr<int> token;
  std::weak_ptr<int> *observed;
  explicit H(std::weak_ptr<int> &out) : observed(&out) {}
  std::unique_ptr<Handle> Clone() const override {
    ++expected.clones;
    if (fail)
      throw std::runtime_error("resource clone sentinel");
    if (empty)
      return {};
    auto result = std::make_unique<H>(*this);
    result->token = std::make_shared<int>(1);
    *observed = result->token;
    result->set_stream(reinterpret_cast<void *>(31));
    result->set_workspace(reinterpret_cast<void *>(32));
    result->set_workspace_size_in_bytes(33);
    return result;
  }
};
class N final : public Operator<RmsNorm, Device::Type::kCpu> {
  using Base = Operator<RmsNorm, Device::Type::kCpu>;

public:
  N(const Config &, Tensor a, Tensor w, float eps, Tensor out)
      : Base(a, w, eps, out) {}
  void operator()(Tensor a, Tensor w, float eps, Tensor out) const override {
    ++expected.calls;
    require(stream_ == expected.stream && workspace_ == expected.workspace &&
                workspace_size_in_bytes_ == expected.size,
            "fused live fields differ");
    require(bool(handle_ptr_) == expected.saved,
            "fused saved handle presence differs");
    if (handle_ptr_)
      require(dynamic_cast<const H *>(handle_ptr_.get()) &&
                  handle_ptr_->stream() == expected.saved_stream &&
                  handle_ptr_->workspace() == expected.saved_workspace &&
                  handle_ptr_->workspace_size_in_bytes() == expected.saved_size,
              "fused Clone fields overwritten or dynamic type lost");
    Base::operator()(a, w, eps, out);
  }
};
struct ResourceId {
  inline static constexpr std::string_view value = "resource.rms";
};
struct ResourceRecipe {
  static constexpr auto entries() {
    return compat::fixed_import::describe_overload<
        RmsNorm, N, C, ResourceId, Device::Type::kCpu, 0>();
  }
};
using ResourceAssembly = compat::fixed_import::Assembly<ResourceRecipe>;
} // namespace resource_review
int resource_protocol(bool fixed) {
  using namespace resource_review;
  try {
    Inputs input;
    auto registry = std::make_unique<sdk::Registry>();
    expected = {};
    const auto id = std::string(std::get<0>(ResourceAssembly::entries).provider.id);
    if (fixed)
      ResourceAssembly::attach(*registry);
    else
      registry->add<C>(compat::make_imported_provider<RmsNorm, N, C, true>(
          id, Device::Type::kCpu, 0, compat::pinned_import_qualification<N, C>()));
    auto factory_resource = std::make_shared<int>(1);
    const std::weak_ptr<int> observed_factory_resource = factory_resource;
    compat::LegacyRegistry::add_owned_route<C>(
        *registry, "RmsNorm", Device::Type::kCpu, fixed ? 1 : 0, id, true,
        [resource = std::move(factory_resource)](
            auto anchor, const auto &ctx, const auto &args,
           const auto &attrs) -> std::unique_ptr<Operator<RmsNorm>> {
          require(*resource == 1, "missing legacy factory resource");
          return std::make_unique<compat::FusedOperator<RmsNorm, N, C>>(
              std::move(anchor), ctx, args, attrs, 0);
        });
    registry->freeze();
    Config cfg;
    cfg.set_implementation_index(0);
    auto op = make<C>(*registry, cfg, input.full());
    registry.reset();
    require(!observed_factory_resource.expired(),
            "legacy object lost a factory resource with its Registry");
    const auto &constant = *op;
    std::weak_ptr<int> prior, next;
    H original(prior);
    original.set_stream(reinterpret_cast<void *>(11));
    original.set_workspace(reinterpret_cast<void *>(12));
    original.set_workspace_size_in_bytes(13);
    expected.stream = original.stream();
    expected.workspace = original.workspace();
    expected.size = 13;
    expected.saved = true;
    expected.saved_stream = reinterpret_cast<void *>(31);
    expected.saved_workspace = reinterpret_cast<void *>(32);
    expected.saved_size = 33;
    (*op)(original, input.input, input.weight, input.eps, input.out);
    input.check(input.eps);
    require(expected.clones == 1 && !prior.expired(),
            "explicit handle not uniquely retained");
    expected.stream = reinterpret_cast<void *>(41);
    expected.workspace = reinterpret_cast<void *>(42);
    expected.size = 43;
    op->set_stream(expected.stream);
    op->set_workspace(expected.workspace);
    op->set_workspace_size_in_bytes(expected.size);
    constant(input.input, input.weight, input.out);
    input.check(input.eps);
    require(expected.clones == 1 && !prior.expired(),
            "const call changed saved clone");
    H replacement(next);
    replacement.fail = true;
    rejects([&] { op->set_handle(replacement); }, "resource clone sentinel");
    require(!prior.expired(), "throwing Clone retired saved owner");
    constant(input.input, input.weight, input.out);
    replacement.fail = false;
    op->set_handle(replacement);
    require(prior.expired() && !next.expired(),
            "successful set_handle did not immediately replace owner");
    constant(input.input, input.weight, input.out);
    constant(input.input, input.weight, input.out);
    require(!next.expired(),
            "consumed pending clone lost on second const call");
    replacement.empty = true;
    op->set_handle(replacement);
    require(next.expired(), "null Clone did not immediately release owner");
    expected.saved = false;
    constant(input.input, input.weight, input.out);
    require(expected.calls == 6 && expected.clones == 4,
            "resource case omitted or extra Clone");
    op.reset();
    require(observed_factory_resource.expired(),
            "legacy object retained a factory resource after destruction");
    std::cout << "PASS Fused resource protocol 6 invocations / 4 Clone calls; "
                 "saved/live fields, manual workspace, throw, replacement, "
                 "null, const reuse\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

namespace external_test {
struct Bare {
  static constexpr const char *key = "review.bare@1";
  static constexpr const char *hash = "review.bare.hash";
  using Args = int;
  using Metadata = int;
  using Attrs = int;
  static int metadata(int x) { return x; }
  static Support validate(const Context &, int, int, bool) {
    return Support::Yes();
  }
};
struct FamilyWithoutOwner {
  using Args = int;
};
struct HasFamily : Bare {
  static constexpr const char *key = "review.family@1";
  static constexpr const char *hash = "review.family.hash";
  using ExecutionFamily = FamilyWithoutOwner;
};
class IncompleteOwner;
struct FamilyWithForwardOwner {
  using Args = int;
  using OwnerInterface = IncompleteOwner;
};
struct HasForwardOwner : Bare {
  static constexpr const char *key = "review.forward@1";
  static constexpr const char *hash = "review.forward.hash";
  using ExecutionFamily = FamilyWithForwardOwner;
};
template <class C> struct Plain final : sdk::Kernel<C> {
  static inline int executions = 0;
  void execute(const Context &, const int &, const int &) override {
    ++executions;
  }
};
template <class C> void ordinary() {
  // Existing five-field aggregate source, without any Owner/factory opt-in.
  sdk::Provider<C> p{
      C::key, C::hash,
      [](const Context &, const int &, const int &) { return Support::Yes(); },
      [](const Context &, const int &, const int &) {
        return std::make_unique<Plain<C>>();
      },
      Device::Type::kCpu};
  sdk::Registry registry;
  registry.add<C>(std::move(p));
  registry.set_default<C>(C::key);
  registry.freeze();
  Context ctx(Device(Device::Type::kCpu));
  auto plan = registry.prepare<C>(ctx, 4, 0);
  plan.run(ctx, 4);
  bool rejected = false;
  try {
    plan.run(ctx, 5);
  } catch (const std::invalid_argument &e) {
    rejected = std::string(e.what()) == "prepared tensor metadata changed";
  }
  if (!rejected || Plain<C>::executions != 1)
    throw std::runtime_error("ordinary strict behavior changed");
}

void contracts_without_owner() {
  static_assert(std::is_empty_v<compat::LegacyOwnerFactory<Bare>>);
  static_assert(std::is_empty_v<compat::LegacyOwnerFactory<HasFamily>>);
  static_assert(
      !std::is_empty_v<compat::LegacyOwnerFactory<HasForwardOwner>>);
  ordinary<Bare>();
  ordinary<HasFamily>();
  ordinary<HasForwardOwner>();
  std::cout
      << "PASS external ordinary contracts 3/3; no-family, no-owner, "
         "incomplete-owner; five-field aggregate; strict metadata rejection\n";
}

} // namespace external_test

template <class Exception, class F>
void rejects_exact(F &&function, const char *message) {
  try {
    function();
  } catch (const Exception &error) {
    require(typeid(error) == typeid(Exception),
            "exception dynamic type changed");
    require(std::string(error.what()) == message, "exception text changed");
    return;
  }
  throw std::runtime_error("expected exact exception");
}

struct CountContract : C {
  inline static int metadata_calls = 0;
  static Metadata metadata(const Args &args) {
    ++metadata_calls;
    return C::metadata(args);
  }
};

void eligibility_and_snapshot_matrix() {
  // [pinned, callback, facet]: a callback alone cannot widen qualification.
  for (int variant = 0; variant < 4; ++variant) {
    Stats s;
    current = &s;
    Inputs in;
    sdk::Registry registry;
    auto module = std::make_shared<Module>(s);
    const bool pinned = variant != 2, factory = variant == 0 || variant == 2;
    const bool facet = variant != 3;
    add<CountContract>(registry, s, module, pinned, factory, 0, facet);
    module.reset();
    registry.freeze();
    TraceConfig config(s);
    CountContract::metadata_calls = 0;
    auto op = make<CountContract>(registry, config, in.full());
    auto *stored = dynamic_cast<compat::StoredPlan<CountContract> *>(
        &op->prepared_state());
    require(s.queries == 1 && s.ctors == 1,
            "construction repeated capability query/constructor");
    if (variant == 0) {
      require(!stored && s.factories == 1 && s.prepares == 0 && s.clones == 1 &&
                  CountContract::metadata_calls == 0,
              "fully eligible route did not use Fused storage");
    } else {
      require(stored && s.factories == 0 && s.prepares == 1,
              "ineligible callback was entered");
      require(CountContract::metadata_calls == (variant == 1 ? 0 : 1),
              "fallback strict snapshot eligibility changed");
      if (variant == 1) {
        Context ctx(Device(Device::Type::kCpu));
        rejects_exact<std::invalid_argument>(
            [&] { stored->plan.run(ctx, in.full()); },
            "prepared plan has no strict execution snapshot");
      }
      if (variant == 2)
        require(s.clones == 2, "ordinary owning selection lost Clone protocol");
      if (variant == 3)
        require(!stored->has_binding(), "missing native facet was fabricated");
    }
  }
  // AUTO must use the real mixed-route owning decision, even if the winner is
  // pinned.
  Stats s;
  current = &s;
  Inputs in;
  sdk::Registry registry;
  auto module = std::make_shared<Module>(s);
  add<CountContract>(registry, s, module, true, true, 0);
  add<CountContract>(registry, s, module, false, true, 1);
  module.reset();
  registry.freeze();
  TraceConfig config(s);
  config.set_implementation_index(Config::kAutomaticImplementation);
  CountContract::metadata_calls = 0;
  auto op = make<CountContract>(registry, config, in.full());
  require(dynamic_cast<compat::StoredPlan<CountContract> *>(
              &op->prepared_state()) &&
              s.factories == 0 && s.prepares == 1 && s.queries == 1 &&
              s.clones == 2 && CountContract::metadata_calls == 1,
          "mixed AUTO owning selection entered Fused storage");
}

void public_preparation_keeps_strict_state() {
  Stats s;
  current = &s;
  Inputs in;
  sdk::Registry registry;
  auto module = std::make_shared<Module>(s);
  add<CountContract>(registry, s, module, true, true);
  module.reset();
  registry.freeze();
  Config config;
  config.set_implementation_index(0);
  compat::SelectionConfiguration selection(config, true);
  Context ctx(Device(Device::Type::kCpu));
  for (bool legacy : {false, true}) {
    CountContract::metadata_calls = 0;
    const auto before = s.queries;
    auto plan = legacy ? compat::LegacyRegistry::prepare<CountContract>(
                             registry, ctx, in.full(), selection.attrs(), 0)
                       : registry.prepare<CountContract>(
                             ctx, in.full(), selection.attrs(),
                             Policy{std::string(C::key) + ":0"});
    require(CountContract::metadata_calls == 1 && s.factories == 0 &&
                s.queries == before + 1,
            "public prepare consumed legacy factory or lost full state");
    plan.run(ctx, in.full());
    in.check(in.eps);
    require(s.queries == before + 2,
            "strict execution stopped querying live support");
    Tensor changed(in.x.data(), {2, 32}, DataType::kFloat32, ctx.device);
    C::Args different{changed, in.weight, in.eps, in.out};
    rejects_exact<std::invalid_argument>([&] { plan.run(ctx, different); },
                                         "prepared tensor metadata changed");
  }
}

struct ValidationError : std::runtime_error {
  ValidationError() : std::runtime_error("validation sentinel") {}
};
struct OrderContract : C {
  inline static int calls = 0, mode = 0;
  static Support validate(const Context &context, const Args &args,
                          const Attrs &attrs, bool execution) {
    ++calls;
    if (mode == 1)
      return Support::No("validation rejection");
    if (mode == 2)
      throw ValidationError();
    return C::validate(context, args, attrs, execution);
  }
};
void selection_validation_constructor_order() {
  for (int mode = 0; mode < 6; ++mode) {
    Stats s;
    current = &s;
    Inputs in;
    sdk::Registry registry;
    auto module = std::make_shared<Module>(s);
    add<OrderContract>(registry, s, module, true, true);
    module.reset();
    registry.freeze();
    TraceConfig config(s);
    OrderContract::calls = 0;
    OrderContract::mode = 0;
    const auto act = [&] { make<OrderContract>(registry, config, in.full()); };
    if (mode == 0) {
      s.allow = false;
      rejects_exact<std::invalid_argument>(act,
                                           "requested operator implementation "
                                           "does not support these parameters");
    } else if (mode == 1) {
      s.query_throw = true;
      rejects_exact<QueryError>(act, "query sentinel");
    } else if (mode == 2) {
      OrderContract::mode = 1;
      rejects_exact<std::invalid_argument>(act, "validation rejection");
    } else if (mode == 3) {
      OrderContract::mode = 2;
      rejects_exact<ValidationError>(act, "validation sentinel");
    } else if (mode == 4) {
      s.ctor_throw = true;
      rejects_exact<std::runtime_error>(act, "constructor sentinel");
    } else {
      config.fail = true;
      rejects_exact<std::runtime_error>(act, "clone sentinel");
    }
    require(s.queries == 1 && OrderContract::calls == (mode < 2 ? 0 : 1),
            "selection/validation order changed");
    require(s.ctors == (mode < 4 ? 0 : 1) && s.clones == (mode == 5 ? 1 : 0),
            "constructor/Clone ran before validation or retried");
    require(s.prepares == 0, "factory exception retried ordinary preparation");
  }
  OrderContract::mode = 0;
}

void explicit_registration_and_public_make() {
  using Exact = Operator<RmsNorm, Device::Type::kCpu>;
  for (bool fused : {false, true}) {
    sdk::Registry registry;
    if (fused)
      compat::Binding<RmsNorm>::add<Exact>(registry, "test.rms.fused",
                                           Device::Type::kCpu, 0,
                                           compat::legacy_fused_object);
    else
      compat::Binding<RmsNorm>::add<Exact>(registry, "test.rms.plain",
                                           Device::Type::kCpu, 0,
                                           compat::legacy_interface_only);
    registry.freeze();
    RegistryScope scope(registry);
    Inputs in;
    Config config;
    config.set_implementation_index(0);
    auto op = RmsNorm::Make(config, in.input, in.weight, in.eps, in.out);
    require((dynamic_cast<compat::StoredPlan<C> *>(&op->prepared_state()) ==
             nullptr) == fused,
            "explicit registration tag did not control storage eligibility");
    const auto &constant = *op;
    constant(in.input, in.weight, in.out);
    in.check(in.eps);
    const float live = .75f;
    constant(in.input, in.weight, live, in.out);
    in.check(live);
  }
}

struct WrongState final
    : compat::StoredExecution<compat::ExecutionFamily<Add>> {
  inline static int destroyed = 0;
  WrongState() : StoredExecution(Device(Device::Type::kCpu)) {}
  ~WrongState() override { ++destroyed; }
  bool has_binding() const override { return true; }
  std::size_t workspace_size_in_bytes() const override { return 0; }
  bool capture_safe() const override { return false; }
  void reset_owner() noexcept override {}
  void
  run_binding(const Context &, const compat::ExecutionFamily<Add>::Args &,
              const compat::ExecutionFamily<Add>::InvocationState &) override {}
};
void wrong_family_and_empty_owner_rejected() {
  rejects_exact<std::invalid_argument>(
      [] { Operator<RmsNorm> op(std::unique_ptr<compat::PlanState>{}); },
      "prepared execution family differs from operator");
  WrongState::destroyed = 0;
  rejects_exact<std::invalid_argument>(
      [] { Operator<RmsNorm> op(std::make_unique<WrongState>()); },
      "prepared execution family differs from operator");
  require(WrongState::destroyed == 1, "rejected wrong-family state leaked");
}

void registry_destroyed_during_successful_clone() {
  Stats s;
  current = &s;
  Inputs in;
  auto r = registry(s);
  TraceConfig config(s);
  config.destroy_registry = &r;
  auto op = make<C>(*r, config, in.full());
  require(!r && s.module_live && s.queries == 1 && s.ctors == 1 &&
              s.clones == 1 && s.factories == 1 && !s.prepares,
          "Registry destruction inside Clone lost the selected owner");
  const auto &constant = *op;
  constant(in.input, in.weight, in.out);
  in.check(in.eps);
  op.reset();
  require(!s.module_live && s.valid_lifetime && s.destroyed == 1 &&
              s.events[s.size - 1] == ModuleEnd,
          "successful Clone path released provider before native owners");
}

namespace infini::ops::sdk {
const Registry &global_registry() {
  if (!selected_registry)
    throw std::logic_error("test registry was not selected");
  return *selected_registry;
}
} // namespace infini::ops::sdk

int main() {
  try {
    int groups = 0;
    const auto run = [&](auto function) {
      function();
      ++groups;
    };
    run([] { lifecycle(false); });
    run([] { lifecycle(true); });
    run(math_and_setters);
    run(failures_and_fallbacks);
    run(temporary_lifetime_and_resources);
    run(ordinary_and_partial_anchor);
    run(fallback_move_count);
    run(state_failure_after_clone);
    run(selection_failures_before_clone);
    run([] {
      require(resource_protocol(false) == 0, "Dynamic fused resource protocol failed");
      require(resource_protocol(true) == 0, "Fixed fused resource protocol failed");
    });
    run(external_test::contracts_without_owner);
    run(eligibility_and_snapshot_matrix);
    run(public_preparation_keeps_strict_state);
    run(selection_validation_constructor_order);
    run(explicit_registration_and_public_make);
    run(projected_construction_counts);
    run(wrong_family_and_empty_owner_rejected);
    run(registry_destroyed_during_successful_clone);
    require(groups == 18, "Fused storage scenario group omitted");
    std::cout << "PASS legacy Fused object 18/18 scenario groups; CPU oracle "
                 "and ownership only; no performance qualification\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL legacy Fused object: " << error.what() << '\n';
    return 1;
  }
}
