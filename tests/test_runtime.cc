#include <infini/ops/build_config.h>
#include <infini/ops/functional.h>
#if INFINIOPS_ENABLE_LEGACY
#include <infini/ops.h>
#endif

#include <limits>
#include <type_traits>

#include <infini/ops/testing/add_suite.h>

using namespace infini::ops;
using testing::require;
using testing::tensor;
using Contract = contracts::Add;
static_assert(std::is_same<Tensor, infini::rt::TensorView>::value,
              "must use the real InfiniRT TensorView");

template <class F> void rejects(F operation, const char *message) {
  bool threw = false;
  try {
    operation();
  } catch (const std::exception &) {
    threw = true;
  }
  require(threw, message);
}

struct Counters {
  int support = 0;
  int prepare = 0;
  int execute = 0;
  int clone = 0;
  int acquire = 0;
  int release = 0;
};
class CountingKernel final : public sdk::Kernel<Contract> {
public:
  CountingKernel(std::shared_ptr<Counters> counts, bool fail, std::size_t bytes)
      : counts_(std::move(counts)), fail_(fail), bytes_(bytes) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &) override {
    ++counts_->execute;
    auto out = args.out;
    static_cast<float *>(out.data())[0] = 123;
    if (fail_)
      throw std::runtime_error("provider failed after a visible write");
  }

private:
  std::shared_ptr<Counters> counts_;
  bool fail_;
  std::size_t bytes_;
};
sdk::Provider<Contract> counting_provider(std::string id,
                                          std::shared_ptr<Counters> counts,
                                          bool support = true,
                                          bool fail = false,
                                          std::size_t bytes = 0) {
  return {std::move(id), Contract::hash,
          [counts, support](const Context &, const Contract::Args &,
                            const Contract::Attrs &) {
            ++counts->support;
            return support ? Support::Yes()
                           : Support::No("test provider rejects capability");
          },
          [counts, fail, bytes](const Context &, const Contract::Args &,
                                const Contract::Attrs &) {
            ++counts->prepare;
            return std::make_unique<CountingKernel>(counts, fail, bytes);
          }};
}
static WorkspaceLease counted_workspace(const std::shared_ptr<Counters> &counts,
                                         std::size_t bytes) {
  ++counts->acquire;
  return {std::shared_ptr<void>(new char[bytes],
                                [counts](void *p) {
                                  delete[] static_cast<char *>(p);
                                  ++counts->release;
                                }),
          bytes};
}

#if INFINIOPS_ENABLE_LEGACY
class AllocatingHandle final : public Handle {
public:
  explicit AllocatingHandle(std::shared_ptr<Counters> counts)
      : counts_(std::move(counts)) {}
  std::unique_ptr<Handle> Clone() const override {
    ++counts_->clone;
    // Match fixed InfiniLM RuntimeWorkspaceHandle exactly: Clone keeps only
    // submission fields, intentionally dropping the Runtime allocator callback.
    return std::make_unique<Handle>(*this);
  }
  WorkspaceLease acquire_workspace(std::size_t bytes) const override {
    return counted_workspace(counts_, bytes);
  }

private:
  std::shared_ptr<Counters> counts_;
};
#endif

// A valid package callback can have the same name as its generated anchor.
namespace {
void register_name_collision(sdk::Registry &local) { local.freeze(); }
}
#define INFINIOPS_PACKAGE_ANCHOR register_name_collision
INFINIOPS_REGISTER_PACKAGE(register_name_collision)
#undef INFINIOPS_PACKAGE_ANCHOR

int main() {
  try {
    sdk::Registry local_package;
    sdk::register_name_collision(local_package);
    require(local_package.frozen(), "package callback was shadowed");
    const auto &registry = sdk::global_registry();
    auto providers = registry.provider_ids<Contract>(Device::Type::kCpu);
    // Batch registration can expose multiple contracts/views per source
    // anchor. Its package consumer checks the exact expected runtime IDs;
    // the assembler deliberately reports -1 instead of guessing that count.
#if EXPECTED_PROVIDER_COUNT >= 0
    require(registry.registered_provider_count() == EXPECTED_PROVIDER_COUNT,
            "assembled provider count mismatch");
#endif
    std::size_t shared_cases = 0;
    for (const auto &provider : providers)
      shared_cases += testing::run_add_suite(registry, provider);
    Context ctx(Device(Device::Type::kCpu));
    std::vector<float> a{1, 2, 3}, b{4, 5, 6}, out(3, -1);
    auto av = tensor(a, {3}, {1}), bv = tensor(b, {3}, {1}),
         ov = tensor(out, {3}, {1});
    Contract::Args args{av, bv, ov};

    // Address-free planning and dynamic address rebinding.
    auto null_a = av, null_b = bv, null_out = ov;
    null_a.data() = nullptr;
    null_b.data() = nullptr;
    null_out.data() = nullptr;
    auto plan =
        registry.prepare<Contract>(ctx, {null_a, null_b, null_out}, {2});
    require(plan.provider_id() == "cpu.native.add_v2",
            "default changed due to extra providers");
    plan.run(ctx, args);
    testing::equal_values(out, {9, 12, 15});
    std::vector<float> a2{10, 20, 30}, b2{-1, -2, -3}, out2(3);
    auto a2v = tensor(a2, {3}, {1}), b2v = tensor(b2, {3}, {1}),
         o2v = tensor(out2, {3}, {1});
    plan.run(ctx, {a2v, b2v, o2v});
    testing::equal_values(out2, {8, 16, 24});
    auto wrong_shape = tensor(a2, {1, 3}, {3, 1});
    rejects([&] { plan.run(ctx, {wrong_shape, b2v, o2v}); },
            "metadata change was accepted");
    auto wrong_stride = tensor(a2, {3}, {0});
    rejects([&] { plan.run(ctx, {wrong_stride, b2v, o2v}); },
            "stride change was accepted");
    rejects([&] { plan.run(ctx, args, {3}); }, "attribute change was accepted");
    rejects([&] { plan.run(ctx, {null_a, bv, ov}); },
            "null storage execution was accepted");
    require(registry.can_prepare<Contract>(ctx, {av, bv, av}, {}).supported,
            "exact input alias rejected");
    std::vector<float> overlap(4);
    auto src = tensor(overlap, {3}, {1}), dst = src;
    dst.data() = overlap.data() + 1;
    require(!registry.can_prepare<Contract>(ctx, {src, bv, dst}, {}),
            "partial output alias accepted");
    auto broadcast_out = tensor(out, {3}, {0});
    require(!registry.can_prepare<Contract>(ctx, {av, bv, broadcast_out}, {}),
            "overlapping output accepted");
    auto negative = tensor(a, {3}, {-1});
    require(!registry.can_prepare<Contract>(ctx, {negative, bv, ov}, {}),
            "negative stride accepted");
    auto bad_dtype =
        Tensor(a.data(), Tensor::Shape{3}, DataType::kInt32, ctx.device);
    require(!registry.can_prepare<Contract>(ctx, {bad_dtype, bv, ov}, {}),
            "mixed dtypes accepted");
    auto integers = Tensor(nullptr, Tensor::Shape{3}, DataType::kInt32, ctx.device);
    require(!registry.can_prepare<Contract>(
                ctx, {integers, integers, integers}, {std::numeric_limits<double>::infinity()}),
            "nonfinite integer alpha accepted");
    require(!registry.can_prepare<Contract>(ctx, args, {}, Policy{"missing"}),
            "unknown provider accepted");
    auto wrong_device = Context(Device(Device::Type::kCpu, 1));
    rejects([&] { plan.run(wrong_device, args); },
            "device changed after preparation");

    // Registration and support gates are real boundaries, not advisory
    // metadata.
    auto counts = std::make_shared<Counters>();
    sdk::Registry local;
    local.add(counting_provider("test.reject", counts, false));
    rejects([&] { local.add(counting_provider("test.reject", counts)); },
            "duplicate provider accepted");
    auto mismatched = counting_provider("test.hash", counts);
    mismatched.contract_hash = "wrong";
    rejects([&] { local.add(std::move(mismatched)); },
            "contract hash mismatch accepted");
    rejects([&] { local.prepare<Contract>(ctx, args, {}); },
            "unfrozen registry used");
    local.set_default<Contract>("test.reject");
    local.freeze();
    rejects([&] { local.add(counting_provider("late", counts)); },
            "late registration accepted");
    rejects([&] { local.set_default<Contract>("test.reject"); },
            "late default change accepted");
    require(!local.can_prepare<Contract>(ctx, args, {}),
            "unsupported provider accepted");
    rejects([&] { local.prepare<Contract>(ctx, args, {}); },
            "unsupported provider prepared");
    require(counts->prepare == 0 && counts->execute == 0,
            "support rejection caused side effects");

    sdk::Registry unique;
    unique.add(counting_provider("only", counts));
    unique.freeze();
    require(unique.prepare<Contract>(ctx, args, {}).provider_id() == "only",
            "unique provider did not become the default");
    sdk::Registry ambiguous;
    ambiguous.add(counting_provider("first", counts));
    ambiguous.add(counting_provider("second", counts));
    rejects([&] { ambiguous.freeze(); },
            "ambiguous default selected by load order");
    require(!ambiguous.frozen(), "failed freeze partially published registry");
    ambiguous.set_default<Contract>("second");
    ambiguous.freeze();
    require(ambiguous.prepare<Contract>(ctx, args, {}).provider_id() ==
                "second",
            "explicit package default ignored");

    // An execution failure after mutation never retries another provider.
    auto failed = std::make_shared<Counters>(),
         alternative = std::make_shared<Counters>();
    sdk::Registry failures;
    failures.add(counting_provider("fails", failed, true, true));
    failures.add(counting_provider("other", alternative));
    failures.set_default<Contract>("fails");
    failures.freeze();
    auto failing = failures.prepare<Contract>(ctx, args, {});
    rejects([&] { failing.run(ctx, args); }, "execution failure hidden");
    require(out[0] == 123 && failed->execute == 1 &&
                alternative->execute == 0 && alternative->prepare == 0,
            "failed execution was retried");
    auto selected = failures.prepare<Contract>(ctx, args, {}, Policy{"other"});
    require(selected.provider_id() == "other",
            "explicit provider selection ignored");

    // Direct execution uses supplied workspace, while call may acquire it.
    auto resources = std::make_shared<Counters>();
    sdk::Registry workspace_registry;
    workspace_registry.add(
        counting_provider("workspace", resources, true, false, 64));
    workspace_registry.set_default<Contract>("workspace");
    workspace_registry.freeze();
#if INFINIOPS_ENABLE_LEGACY
    AllocatingHandle handle(resources);
    auto host_context = detail::context_from_handle(handle, ctx.device);
#else
    Context host_context(ctx.device);
    host_context.acquire_workspace = [resources](std::size_t bytes) {
      return counted_workspace(resources, bytes);
    };
#endif
    auto workspace_plan =
        workspace_registry.prepare<Contract>(host_context, args, {});
    auto foreign_workspace = host_context;
    foreign_workspace.device = wrong_device.device;
    rejects([&] { workspace_plan.call(foreign_workspace, args); },
            "workspace plan ran on a different device");
    require(resources->acquire == 0, "foreign device invoked the allocator");
    rejects([&] { workspace_plan.run(host_context, args); },
            "direct run allocated hidden workspace");
    require(resources->acquire == 0, "direct run called allocator");
    workspace_plan.call(host_context, args);
    require(resources->clone == INFINIOPS_ENABLE_LEGACY && resources->acquire == 1 &&
                resources->release == 1,
            "workspace lease or Clone protocol broken");
    char explicit_storage[64];
    host_context.workspace = explicit_storage;
    host_context.workspace_size_in_bytes = sizeof(explicit_storage);
    workspace_plan.call(host_context, args);
    require(resources->acquire == 1,
            "explicit workspace did not take precedence");
    host_context.workspace_size_in_bytes = 1;
    rejects([&] { workspace_plan.call(host_context, args); },
            "short workspace silently replaced");

#if INFINIOPS_ENABLE_LEGACY
    // Actual old spelling and new spelling share the same assembled registry.
    const auto config = Add::DefaultConfig(Device::Type::kCpu);
    require(Add::CanMake(config, av, bv, 2.0, ov), "legacy CanMake failed");
    require(!Add::CanMake(config, av, bv, 1.0, av) &&
            !Add::CanMake(config, integers, integers, 1.0, integers) &&
            !Add::CanMake(config, av, bv, 1e100, ov),
            "legacy support widened after unifying Add");
    auto zero = Add::Make(config, av, bv, 0.0, ov);
    (*zero)(handle, av, bv, -0.0, ov);
    testing::equal_values(out, {1, 2, 3});
    rejects([&] { (*zero)(handle, av, bv, 0.0, av); },
            "legacy rebind accepted output aliasing");
    Add::Call(handle, config, av, bv, 2.0, ov);
    testing::equal_values(out, {9, 12, 15});
    std::unique_ptr<Operator<Add>> legacy =
        Add::Make(config, null_a, null_b, 2.0, null_out);
    require(legacy->workspace_size_in_bytes() == 0 && !legacy->capture_safe(),
            "legacy metadata wrong");
    (*legacy)(handle, av, bv, 2.0, ov);
    testing::equal_values(out, {9, 12, 15});
    rejects([&] { (*legacy)(handle, av, bv, 1.0, ov); },
            "legacy prepared alpha mutation accepted");
    Add::Call(av, bv, ov);
    testing::equal_values(out, {5, 7, 9});
    Config missing;
    missing.set_implementation_index(9);
    require(!Add::CanMake(missing, av, bv, ov),
            "unimplemented legacy slot accepted");
    require(Add::active_implementation_indices(Device::Type::kCpu) ==
                std::vector<std::size_t>{0},
            "external providers changed legacy indices");
#endif
    functional::add(ctx, av, bv, ov, {2});
    testing::equal_values(out, {9, 12, 15});
    std::cout << "PASS shared_cases=" << shared_cases
              << " boundary_groups=7 legacy=" << std::boolalpha
              << static_cast<bool>(INFINIOPS_ENABLE_LEGACY) << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
