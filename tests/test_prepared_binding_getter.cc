// Public Kernel getter boundaries; no native operators or device execution.
#include <infini/ops/provider_sdk.h>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>

using namespace infini::ops;
namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F action, const char *message) {
  try {
    action();
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()) == message, "wrong rejection reason");
    return;
  }
  throw std::runtime_error("missing rejection");
}
struct Family {
  using Args = int;
};
struct WrongFamily {
  using Args = int;
};
struct Contract {
  static constexpr const char *key = "test.binding.getter@1";
  static constexpr const char *hash = "test.binding.getter.hash";
  static constexpr const char *operator_name = "TestBindingGetter";
  using ExecutionFamily = Family;
  using Args = int;
  using Metadata = int;
  using Attrs = int;
  static Metadata metadata(int value) { return value; }
  static Support validate(const Context &, int, int, bool) {
    return Support::Yes();
  }
};
struct NoFamilyContract {
  static constexpr const char *key = "test.binding.getter.no-family@1";
  static constexpr const char *hash = "test.binding.getter.no-family.hash";
  using Args = int;
  using Metadata = int;
  using Attrs = int;
  static Metadata metadata(int value) { return value; }
  static Support validate(const Context &, int, int, bool) {
    return Support::Yes();
  }
};
struct Counts {
  int constructed = 0;
  int destroyed = 0;
  int getter = 0;
  int budget = 0;
  int strict = 0;
  int binding = 0;
  int queries = 0;
  const void *address = nullptr;
};
struct Prefix {
  virtual ~Prefix() = default;
  std::size_t padding[3]{};
};
struct DefaultMI : Prefix,
                   sdk::Kernel<Contract>,
                   sdk::PreparedExecutionBinding<Family> {
  explicit DefaultMI(std::shared_ptr<Counts> value) : counts(std::move(value)) {
    ++counts->constructed;
    counts->address = this;
  }
  ~DefaultMI() override { ++counts->destroyed; }
  void execute(const Context &, const int &, const int &) override {
    ++counts->strict;
  }
  void execute_binding(const Context &, const int &) override {
    require(counts->address == this, "native address moved");
    ++counts->binding;
  }
  std::size_t workspace_size_in_bytes() const override {
    ++counts->budget;
    return 16;
  }
  std::shared_ptr<Counts> counts;
};
struct DirectMI final : DefaultMI {
  using DefaultMI::DefaultMI;
  ExecutionBinding *prepared_execution_binding() noexcept override {
    ++counts->getter;
    return static_cast<sdk::PreparedExecutionBinding<Family> *>(this);
  }
};
struct ThrowBudget final : DefaultMI {
  using DefaultMI::DefaultMI;
  std::size_t workspace_size_in_bytes() const override {
    ++counts->budget;
    throw std::runtime_error("budget query sentinel");
  }
};
struct WrongMI final : sdk::Kernel<Contract>,
                       sdk::PreparedExecutionBinding<WrongFamily> {
  void execute(const Context &, const int &, const int &) override {}
  void execute_binding(const Context &, const int &) override {}
  std::size_t workspace_size_in_bytes() const override {
    throw std::runtime_error("wrong-family budget must not be queried");
  }
};
struct Left : sdk::PreparedExecutionBinding<Family> {};
struct Right : sdk::PreparedExecutionBinding<Family> {};
struct AmbiguousMI final : sdk::Kernel<Contract>, Left, Right {
  void execute(const Context &, const int &, const int &) override {}
  void execute_binding(const Context &, const int &) override {}
  std::size_t workspace_size_in_bytes() const override {
    throw std::runtime_error("ambiguous-family budget must not be queried");
  }
};
struct NoFamilyKernel final : sdk::Kernel<NoFamilyContract> {
  explicit NoFamilyKernel(std::shared_ptr<Counts> value)
      : counts(std::move(value)) {}
  ExecutionBinding *prepared_execution_binding() noexcept override {
    ++counts->getter;
    return nullptr;
  }
  void execute(const Context &, const int &, const int &) override {
    ++counts->strict;
  }
  std::shared_ptr<Counts> counts;
};
template <class K>
void add(sdk::Registry &registry, const std::shared_ptr<Counts> &counts) {
  sdk::Provider<Contract> descriptor;
  descriptor.id = "provider";
  descriptor.contract_hash = Contract::hash;
  descriptor.supports = [counts](const Context &, const int &, const int &) {
    ++counts->queries;
    return Support::Yes();
  };
  descriptor.prepare = [counts](const Context &, const int &, const int &) {
    if constexpr (std::is_constructible_v<K, std::shared_ptr<Counts>>)
      return std::make_unique<K>(counts);
    else
      return std::make_unique<K>();
  };
  registry.add(std::move(descriptor));
  registry.set_default<Contract>("provider");
  registry.freeze();
}
static_assert(noexcept(
    std::declval<sdk::Kernel<Contract> &>().prepared_execution_binding()));
static_assert(!std::is_move_constructible_v<sdk::Registry>);

struct Profile final : sdk::detail::RegistryProfile {
  bool ready = false;
  void prepare_freeze() override { ready = true; }
  bool requires_explicit_default(std::string_view key) const override {
    return key == Contract::key;
  }
};
struct OtherProfile final : sdk::detail::RegistryProfile {
  bool requires_explicit_default(std::string_view) const override { return false; }
};
} // namespace

int main() {
  try {
    int cases = 0;
    const Context context{Device(Device::Type::kCpu)};
    unsigned char workspace[16]{};
    auto ready = context;
    ready.workspace = workspace;
    ready.workspace_size_in_bytes = sizeof(workspace);
    {
      auto counts = std::make_shared<Counts>();
      sdk::Registry registry;
      add<DefaultMI>(registry, counts);
      auto plan = registry.prepare<Contract>(context, 1, 0);
      require(plan.has_binding<Family>(), "default external MI facet lost");
      plan.run_binding<Family>(ready, 1);
      require(counts->binding == 1 && counts->budget == 1,
              "default facet budget/execution changed");
      ++cases;
    }
    {
      auto counts = std::make_shared<Counts>();
      sdk::Registry registry;
      add<DirectMI>(registry, counts);
      auto plan = registry.prepare<Contract>(context, 1, 0);
      require(counts->getter == 1 && counts->budget == 1,
              "getter must be queried once after construction");
      rejects([&] { plan.run_binding<Family>(context, 1); },
              "missing or undersized plan workspace");
      auto wrong_device = ready;
      wrong_device.device = Device(Device::Type::kCpu, 1);
      rejects([&] { plan.run_binding<Family>(wrong_device, 1); },
              "execution binding differs from prepared device");
      rejects([&] { plan.run_binding<WrongFamily>(ready, 1); },
              "prepared provider has no qualified execution binding");
      require(counts->binding == 0, "binding ran before resource checks");
      plan.run_binding<Family>(ready, 1);
      plan.run_binding<Family>(ready, 1);
      require(counts->getter == 1 && counts->budget == 1,
              "cached facet queried again during execution");
      plan.run(ready, 1);
      require(counts->strict == 1 && counts->queries == 2 &&
                  counts->budget == 2,
              "strict live support/budget checks were removed");
      ++cases;
    }
    {
      auto counts = std::make_shared<Counts>();
      sdk::Registry registry;
      add<WrongMI>(registry, counts);
      auto plan = registry.prepare<Contract>(context, 1, 0);
      require(!plan.has_binding<Family>() && !plan.has_binding<WrongFamily>(),
              "wrong family acquired binding");
      ++cases;
    }
    {
      auto counts = std::make_shared<Counts>();
      sdk::Registry registry;
      add<AmbiguousMI>(registry, counts);
      auto plan = registry.prepare<Contract>(context, 1, 0);
      require(!plan.has_binding<Family>(),
              "ambiguous default MI acquired facet");
      ++cases;
    }
    {
      auto counts = std::make_shared<Counts>();
      sdk::Registry registry;
      sdk::Provider<NoFamilyContract> descriptor{
          "no-family", NoFamilyContract::hash,
          [](const Context &, const int &, const int &) {
            return Support::Yes();
          },
          [counts](const Context &, const int &, const int &) {
            return std::make_unique<NoFamilyKernel>(counts);
          }};
      registry.add(std::move(descriptor));
      registry.freeze();
      auto plan = registry.prepare<NoFamilyContract>(context, 1, 0);
      require(!plan.has_binding<Family>(), "no-family contract acquired facet");
      plan.run(context, 1);
      require(counts->getter == 0 && counts->strict == 1,
              "no-family plan queried getter or lost strict execution");
      ++cases;
    }
    {
      auto counts = std::make_shared<Counts>();
      {
        auto survivor = [&] {
          sdk::Registry registry;
          add<DirectMI>(registry, counts);
          return registry.prepare<Contract>(context, 1, 0);
        }();
        const auto address = counts->address;
        auto moved = std::move(survivor);
        require(!survivor.has_binding<Family>(),
                "moved-from facet stayed live");
        moved.run_binding<Family>(ready, 1);
        auto other_counts = std::make_shared<Counts>();
        sdk::Registry other;
        add<DirectMI>(other, other_counts);
        auto destination = other.prepare<Contract>(context, 1, 0);
        destination = std::move(moved);
        require(other_counts->destroyed == 1 && !moved.has_binding<Family>(),
                "move assignment lost old owner or retained source facet");
        destination.run_binding<Family>(ready, 1);
        require(counts->address == address && counts->getter == 1 &&
                    counts->destroyed == 0,
                "Plan move relocated or prematurely destroyed native facet");
      }
      require(counts->destroyed == 1, "native owner did not die exactly once");
      ++cases;
    }
    {
      auto counts = std::make_shared<Counts>();
      sdk::Registry registry;
      add<ThrowBudget>(registry, counts);
      try {
        registry.prepare<Contract>(context, 1, 0);
        throw std::runtime_error("missing budget failure");
      } catch (const std::runtime_error &error) {
        require(std::string(error.what()) == "budget query sentinel",
                "budget exception was normalized or ignored");
      }
      require(counts->constructed == 1 && counts->destroyed == 1 &&
                  counts->budget == 1 && counts->queries == 1,
              "failed binding initialization leaked/retried native");
      ++cases;
    }
    {
      auto counts = std::make_shared<Counts>();
      auto resource = std::make_shared<int>(42);
      std::weak_ptr<int> lifetime = resource;
      sdk::Registry::ProviderRef stale;
      {
        auto binding = [&] {
          sdk::Registry registry;
          registry.install_profile(std::make_unique<Profile>());
          add<DirectMI>(registry, counts);
          require(registry.profile<Profile>()->ready, "profile was not frozen");
          try {
            registry.profile<OtherProfile>();
            throw std::runtime_error("profile type confusion");
          } catch (const std::logic_error &) {}
          stale = registry.registration("provider");
          return registry.prepare_from_profile<Contract>(context, 1, 0,
              [&](auto check) {
                require(check(stale), "profile selection failed");
                return std::move(resource);
              }, [](const auto &, auto prepare) { return prepare(true); });
        }();
        require(!lifetime.expired() && counts->queries == 1 && counts->constructed == 1,
                "profile dropped resources or repeated selection");
        binding.run_binding<Family>(ready, 1);
        rejects([&] { binding.run(ready, 1); }, "prepared plan has no strict execution snapshot");
        sdk::Registry other;
        other.freeze();
        rejects([&] { stale.typed<Contract>(other); }, "foreign or empty provider reference");
      }
      require(lifetime.expired() && counts->destroyed == 1, "profile resource leaked");
      ++cases;
    }
    {
      sdk::Registry registry;
      registry.install_profile(std::make_unique<Profile>());
      constexpr auto cpu = Device::Type::kCpu;
      auto counts = std::make_shared<Counts>();
      auto candidate = [&](const char *id, bool yes) {
        return sdk::Provider<NoFamilyContract>{id, NoFamilyContract::hash,
            [yes](const Context &, int, int) { return yes ? Support::Yes() : Support::No("refused"); },
            [counts](const Context &, int, int) { return std::make_unique<NoFamilyKernel>(counts); }, cpu};
      };
      registry.add(candidate("primary", false));
      registry.add_domain(candidate("domain", true));
      registry.add_challenger<NoFamilyContract>(candidate("alternate", true),
          [](const auto &, const Context &, const int &, const int &, const auto &) { return true; });
      registry.freeze();
      require(registry.prepare<NoFamilyContract>(context, 1, 0).provider_id() == "domain" &&
                  registry.invoke_online<NoFamilyContract>(context, 1, 0, {}),
              "unrelated profile suppressed domain or online selection");
      ++cases;
    }
    constexpr auto expected = 9;
    require(cases == expected, "getter boundary cases were omitted");
    std::cout << "PASS prepared binding getter boundaries " << cases << "/"
              << expected << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
