#include <infini/ops/provider_sdk.h>

#include <atomic>
#include <future>
#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;
using sdk::detail::FixedProviderAccess;
using sdk::detail::FixedProviderCatalog;
using sdk::detail::FixedProviderDescriptor;
constexpr auto cpu = Device::Type::kCpu;
constexpr auto gpu = Device::Type::kNvidia;
const Context cpu_context{Device(cpu)}, gpu_context{Device(gpu)};
const Context other_context{Device(Device::Type::kMoore)};

void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

template <class Error, class F>
void rejects(F call, std::string_view expected) {
  try {
    call();
  } catch (const Error &error) {
    require(error.what() == expected, error.what());
    return;
  }
  throw std::runtime_error("expected rejection");
}

struct Contract {
  static constexpr auto key = "test.fixed-provider@1";
  static constexpr auto hash = "test-fixed-provider-hash";
  using Args = int;
  using Metadata = int;
  struct Attrs {
    bool operator==(const Attrs &) const { return true; }
  };
  static int metadata(int input) { return input; }
  static Support validate(const Context &, int, const Attrs &, bool) {
    return Support::Yes();
  }
};
struct Conflict : Contract {};
struct Other : Contract {
  static constexpr auto key = "test.other-fixed-provider@1";
};

template <class C> struct Kernel final : sdk::Kernel<C> {
  explicit Kernel(std::weak_ptr<int> owner) : owner(std::move(owner)) {}
  void execute(const Context &, const int &, const Contract::Attrs &) override {
    require(!owner.expired(), "prepared kernel lost the provider lease");
  }
  std::weak_ptr<int> owner;
};

template <class C = Contract>
sdk::Provider<C> provider(std::string id, std::optional<Device::Type> device) {
  auto resource = std::make_shared<int>(1);
  return {std::move(id), C::hash,
          [](const Context &, const int &, const Contract::Attrs &) {
            return Support::Yes();
          },
          [resource](const Context &, const int &, const Contract::Attrs &) {
            return std::make_unique<Kernel<C>>(resource);
          },
          device};
}

std::atomic<int> bindings{0};
std::atomic<bool> fail_once{false};
sdk::Registry *reentrant_registry = nullptr;

template <class C = Contract>
sdk::Provider<C> bind(const FixedProviderDescriptor &record) {
  ++bindings;
  if (fail_once.exchange(false))
    throw std::runtime_error("binding failure");
  if (reentrant_registry)
    reentrant_registry->prepare<Contract>(cpu_context, 1, {}, Policy{"z-cpu"});
  return provider<C>(std::string(record.id), record.device);
}

sdk::Provider<Contract> misbind(const FixedProviderDescriptor &record) {
  return provider("different-id", record.device);
}

template <class C = Contract>
constexpr auto row(std::string_view id, std::optional<Device::Type> device = {}) {
  return FixedProviderDescriptor::describe<C, bind<C>>(id, device);
}

constexpr FixedProviderCatalog full{std::array{
    row("z-cpu", cpu), row<Other>("b-other"), row("a-gpu", gpu)}};
constexpr FixedProviderCatalog duplicate{std::array{
    row("same-id"), row<Other>("same-id")}};
constexpr FixedProviderCatalog conflict{std::array{
    row("unique-a"), row<Conflict>("unique-b")}};
constexpr FixedProviderCatalog alternate{std::array{row("b-cpu-alt", cpu)}};
constexpr FixedProviderCatalog separate_type_conflict{
    std::array{row<Conflict>("different-id", cpu)}};
constexpr FixedProviderCatalog bad{std::array{
    FixedProviderDescriptor::describe<Contract, misbind>("incorrect", cpu)}};

void check_registration() {
  sdk::Registry registry;
  rejects<std::invalid_argument>([&] { FixedProviderAccess::attach<duplicate>(registry); },
                                 "duplicate provider ID: same-id");
  rejects<std::invalid_argument>([&] { FixedProviderAccess::attach<conflict>(registry); },
                                 "conflicting public contract identity");
  registry.add(provider("m-dynamic", {}));
  FixedProviderAccess::attach<full>(registry);
  FixedProviderAccess::attach<alternate>(registry);
  rejects<std::invalid_argument>([&] { FixedProviderAccess::attach<full>(registry); },
                                 "duplicate provider ID: a-gpu");
  rejects<std::invalid_argument>([&] {
    FixedProviderAccess::attach<separate_type_conflict>(registry);
  }, "conflicting public contract identity");
  rejects<std::invalid_argument>([&] { registry.add(provider("a-gpu", gpu)); },
                                 "duplicate provider ID: a-gpu");
  rejects<std::invalid_argument>([&] { registry.add(provider<Conflict>("new", {})); },
                                 "conflicting public contract identity");
  rejects<std::invalid_argument>([&] { registry.set_default<Contract>(cpu, "a-gpu"); },
                                 "device default differs from provider's declared device");
  registry.set_default<Contract>(cpu, "z-cpu");
  registry.freeze();
  require(registry.registered_provider_count() == 5, "union count changed");
  require(registry.provider_ids<Contract>() ==
              std::vector<std::string>{"a-gpu", "b-cpu-alt", "m-dynamic", "z-cpu"},
          "union listing omitted an entry or changed ordering");
  require(registry.provider_ids<Contract>(cpu) ==
              std::vector<std::string>{"b-cpu-alt", "m-dynamic", "z-cpu"},
          "union device listing changed");
  require(!registry.can_prepare<Contract>(cpu_context, 1, {}, Policy{"a-gpu"}) &&
              !registry.can_prepare<Contract>(cpu_context, 1, {}, Policy{"b-other"}),
          "ineligible fixed provider passed qualification");
  require(bindings.load() == 0, "metadata queries constructed a provider");
  require(registry.prepare<Contract>(cpu_context, 1, {}).provider_id() == "z-cpu",
          "mixed registry lost its explicit fixed default");
  require(registry.prepare<Contract>(gpu_context, 1, {}).provider_id() == "a-gpu" &&
              registry.prepare<Contract>(other_context, 1, {}).provider_id() == "m-dynamic",
          "mixed registry changed device or agnostic defaults");
  require(registry.prepare<Other>(cpu_context, 1, {}).provider_id() == "b-other",
          "sole fixed provider did not become the implicit default");

  sdk::Registry reverse;
  reverse.add(provider<Conflict>("first", {}));
  rejects<std::invalid_argument>([&] { FixedProviderAccess::attach<full>(reverse); },
                                 "conflicting public contract identity");
  reverse.freeze();
  require(reverse.registered_provider_count() == 1,
          "failed attachment published part of its catalog");
}

void check_first_use() {
  sdk::Registry broken;
  FixedProviderAccess::attach<bad>(broken);
  broken.freeze();
  rejects<std::logic_error>([&] { broken.prepare<Contract>(cpu_context, 1, {}); },
                            "fixed provider binding differs from its descriptor");

  auto registry = std::make_unique<sdk::Registry>();
  FixedProviderAccess::attach<full>(*registry);
  registry->freeze();
  const Policy select_cpu{"z-cpu"};
  const auto before = bindings.load();
  reentrant_registry = registry.get();
  rejects<std::logic_error>([&] { registry->prepare<Contract>(cpu_context, 1, {}, select_cpu); },
                            "fixed provider binding must not resolve another provider");
  reentrant_registry = nullptr;
  fail_once = true;
  rejects<std::runtime_error>([&] { registry->prepare<Contract>(cpu_context, 1, {}, select_cpu); },
                              "binding failure");
  std::vector<std::future<bool>> tasks;
  for (int i = 0; i < 8; ++i)
    tasks.push_back(std::async(std::launch::async, [&] {
      return bool(registry->can_prepare<Contract>(cpu_context, 1, {}, select_cpu));
    }));
  for (auto &task : tasks)
    require(task.get(), "concurrent first-use qualification failed");
  require(bindings.load() == before + 3,
          "failed binding did not retry exactly once or races duplicated it");
  auto plan = registry->prepare<Contract>(cpu_context, 1, {}, select_cpu);
  registry.reset();
  plan.run(cpu_context, 1);
}
} // namespace

int main() {
  try {
    check_registration();
    check_first_use();
    sdk::Registry mixed;
    FixedProviderAccess::attach<alternate>(mixed);
    mixed.set_default<Contract>("b-cpu-alt");
    mixed.add_primary(provider("source.gpu", gpu));
    rejects<std::invalid_argument>([&] { mixed.add_primary(provider("duplicate", cpu)); },
                                   "primary conflicts with fixed contract");
    mixed.freeze();
    require(mixed.has_default(Contract::key, cpu) && mixed.has_default(Contract::key, gpu),
            "fixed and dynamic defaults must coexist");
    std::cout << "PASS fixed catalog, combined default policy, lazy binding and Plan ownership\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
