#include <infini/ops/testing/add_suite.h>

#include <iostream>
#include <infini/ops/local_providers.h>
int main() {
  try {
    infini::ops::sdk::Registry registry;
    infini::ops::sdk::register_local_providers(registry);
    registry.freeze();
    const auto providers = registry.provider_ids<infini::ops::contracts::Add>();
    infini::ops::testing::require(providers.size() == 1,
                                  "external package must contain one provider");
    infini::ops::testing::run_add_suite(registry, providers.front());
    // The executable has its own assembly function with the same C++ name as
    // the host library. Its registry must not replace the host's assembly on
    // ELF, where default-visible symbols may otherwise be interposed.
    using namespace infini::ops;
    const auto &global = sdk::global_registry();
    testing::require(global.provider_ids<contracts::Add>() ==
                         std::vector<std::string>{"cpu.native.add_v2"},
                     "custom assembly replaced the host provider registry");
    std::vector<float> a{2, 3}, b{4, 5}, out(2);
    auto av = testing::tensor(a, {2}, {1}), bv = testing::tensor(b, {2}, {1});
    auto ov = testing::tensor(out, {2}, {1});
    Context ctx(Device(Device::Type::kCpu));
    std::int32_t value = 3;
    Tensor iv(&value, {1}, DataType::kInt32, ctx.device);
    testing::require(global.can_prepare<contracts::Add>(ctx, {iv, iv, iv}, {}) &&
                         !registry.can_prepare<contracts::Add>(ctx, {iv, iv, iv}, {}),
                     "external FP32 provider claimed integer Add");
    for (double alpha : {-1e100, 1e100})
      testing::require(!registry.can_prepare<contracts::Add>(ctx, {av, bv, ov}, {alpha}),
                       "external provider accepted an out-of-range FP32 scale");
    auto foreign = ctx;
    foreign.stream = &out;
    testing::require(!registry.can_prepare<contracts::Add>(foreign, {av, bv, ov}, {}),
                     "external provider accepted a non-null CPU stream");
    functional::add(ctx, av, bv, ov);
    testing::equal_values(out, {6, 8});
    testing::require(registry.provider_ids<contracts::Add>() == providers,
                     "global initialization modified the custom registry");
    testing::run_add_suite(registry, providers.front());
    std::cout << "PASS installed provider SDK mixed custom+global registry\n";
    std::cout << "PASS installed provider SDK shared suite\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
