#include <infini/ops/provider_sdk.h>
#include <iostream>

using namespace infini::ops;
struct Contract {
  using Args = std::tuple<const int &>;
  using Metadata = int;
  using Attrs = int;
  inline static constexpr const char *key = "audit.borrowed@1";
  inline static constexpr const char *hash = "audit.borrowed.v1";
  static Metadata metadata(const Args &args) { return std::get<0>(args); }
  static bool matches_metadata(const Args &args, const Metadata &stored) {
    return std::get<0>(args) == stored;
  }
  static Support validate(const Context &, const Args &, const Attrs &, bool) {
    return Support::Yes();
  }
};
struct Stats {
  int supports = 0, prepares = 0, executes = 0, destroyed = 0;
  bool allowed = true, fail = false;
  std::function<void()> hook;
};
void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
struct Kernel final : sdk::Kernel<Contract> {
  std::shared_ptr<Stats> stats;
  bool active = false;
  explicit Kernel(std::shared_ptr<Stats> value) : stats(std::move(value)) {}
  ~Kernel() { ++stats->destroyed; }
  void execute(const Context &, const Contract::Args &, const int &) override {
    require(!active, "same kernel entered recursively");
    active = true;
    struct Reset { bool &value; ~Reset() { value = false; } } reset{active};
    ++stats->executes;
    if (stats->hook) stats->hook();
    if (stats->fail) throw std::runtime_error("visible execution failure");
  }
};
std::unique_ptr<sdk::Registry> registry(std::shared_ptr<Stats> stats) {
  auto result = std::make_unique<sdk::Registry>();
  sdk::Provider<Contract> provider;
  provider.id = "audit.provider";
  provider.contract_hash = Contract::hash;
  provider.supports = [stats](const Context &, const auto &, const auto &) {
    ++stats->supports;
    return stats->allowed ? Support::Yes() : Support::No("runtime support rejected");
  };
  provider.prepare = [stats](const Context &, const auto &, const auto &) {
    ++stats->prepares;
    return std::make_unique<Kernel>(stats);
  };
  result->add(std::move(provider));
  result->freeze();
  return result;
}
void submit(const sdk::Registry &r, const int &value) {
  Context ctx(Device(Device::Type::kCpu));
  Contract::Args args(value);
  auto prepare = [&] { return r.prepare<Contract>(ctx, args, 0); };
  sdk::cached_call<Contract>(r, ctx, args, 0, prepare);
}
template <class Call> void rejects(Call call, const std::string &message) {
  bool caught = false;
  try { call(); } catch (const std::exception &error) {
    caught = error.what() == message;
  }
  require(caught, "wrong rejection or execution unexpectedly succeeded");
}
int main() {
  try {
    Context ctx(Device(Device::Type::kCpu));
    int value = 7;
    auto a = std::make_shared<Stats>();
    auto r = registry(a);
    auto plan = [&] { const int temporary = 7; return r->prepare<Contract>(ctx, Contract::Args(temporary), 0); }();
    r.reset();
    plan.run(ctx, Contract::Args(value));
    require(a->executes == 1, "plan did not outlive preparation args/registry");
    a->allowed = false;
    rejects([&] { plan.run(ctx, Contract::Args(value)); }, "runtime support rejected");
    require(a->executes == 1 && a->supports == 3, "run dropped runtime supports validation");
    a->allowed = true;
    value = 8;
    rejects([&] { plan.run(ctx, Contract::Args(value)); }, "prepared tensor metadata changed");
    require(a->executes == 1, "metadata rejection executed provider");
    value = 7;

    auto b = std::make_shared<Stats>(); auto rb = registry(b);
    submit(*rb, value); submit(*rb, value);
    require(b->prepares == 1 && b->executes == 2, "cache did not reuse plan");
    b->allowed = false;
    rejects([&] { submit(*rb, value); }, "runtime support rejected");
    require(b->executes == 2 && b->destroyed == 1, "cache support failure was unsafe");
    b->allowed = true; submit(*rb, value);
    require(b->prepares == 2 && b->executes == 3, "failed cached plan not rebuilt");
    b->fail = true;
    rejects([&] { submit(*rb, value); }, "visible execution failure");
    require(b->executes == 4 && b->destroyed == 2, "execution failure retried or retained kernel");
    b->fail = false; submit(*rb, value);
    require(b->prepares == 3 && b->executes == 5, "cache unusable after failure");

    auto c = std::make_shared<Stats>(); auto rc = registry(c);
    int depth = 0;
    c->hook = [&] { if (depth++ == 0) submit(*rc, value); --depth; };
    submit(*rc, value);
    require(c->prepares == 2 && c->executes == 2 && c->destroyed == 1,
            "reentry reused active plan or retained temporary nested plan");
    c->hook = {}; submit(*rc, value);
    require(c->prepares == 2 && c->executes == 3, "outer cache entry corrupted after reentry");

    auto d = std::make_shared<Stats>(); auto rd = registry(d);
    depth = 0;
    d->hook = [&] { if (depth++ == 0) { rd->clear_plan_cache(); submit(*rd, value); } --depth; };
    submit(*rd, value);
    require(d->prepares == 2 && d->executes == 2 && d->destroyed == 0,
            "clear destroyed active outer kernel");
    d->hook = {}; submit(*rd, value);
    require(d->prepares == 2 && d->executes == 3 && d->destroyed == 1,
            "deferred clear failed or destroyed fresh generation");
    std::cout << "PASS borrowed lifetime, runtime supports, cache failure, reentry, active clear, registry identity\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
