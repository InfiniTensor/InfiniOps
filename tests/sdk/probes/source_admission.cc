#include <infini/ops/contracts/all.h>
#include <iostream>
#include <infini/ops/local_providers.h>
#include <stdexcept>

using namespace infini::ops;

static constexpr auto primary = "cpu_native.cpu.arithmetic.square.impl_0001";
static constexpr auto variant_id = "cpu_native.cpu.arithmetic.square.impl_0002";
#ifdef RENUMBERED
static constexpr auto local_primary = "example_native.cpu.arithmetic.square.impl_0007";
#else
static constexpr auto local_primary = "example_native.cpu.arithmetic.square.impl_0001";
#endif
static constexpr auto local_variant = "example_native.cpu.arithmetic.square.impl_0002";

static void check(const sdk::Registry &registry, const char *base, const char *other) {
  const Device cpu(Device::Type::kCpu, 0);
  const Context ctx(cpu);
  float x[] = {2, -3}, y[] = {0, 0};
  auto bind = [&](float *data) { return Tensor(data, {2}, DataType::kFloat32, cpu); };
  auto plan = registry.prepare<contracts::Square>(ctx, {bind(x), bind(y)}, {});
  if (plan.provider_id() != base)
    throw std::runtime_error("candidate changed default");
  plan.call(ctx, {bind(x), bind(y)});
  plan.call(ctx, {bind(y), bind(x)});
  if (x[0] != 16 || x[1] != 81)
    throw std::runtime_error("incorrect rebinding");
  double input = 16777217, output = 0;
  auto fp64 = [&](double *p) { return Tensor(p, {1}, DataType::kFloat64, cpu); };
  const contracts::Square::Args wide{fp64(&input), fp64(&output)};
  if (registry.can_prepare<contracts::Square>(ctx, wide, {}, Policy{other}))
    throw std::runtime_error("narrow implementation accepted FP64");
  registry.prepare<contracts::Square>(ctx, wide, {}).call(ctx, wide);
  if (output != input * input) throw std::runtime_error("lost FP64 precision");
  auto variant = registry.prepare<contracts::Square>(
      ctx, {bind(x), bind(y)}, {}, Policy{other});
  variant.call(ctx, {bind(x), bind(y)});
  if (y[0] != 256 || y[1] != 6561)
    throw std::runtime_error("incorrect variant output");
}

int main(int argc, char **) {
  if (argc == 2) {
    const Device cpu(Device::Type::kCpu, 0);
    const Context ctx(cpu);
    float x = -3, y = 0;
    current::SquareArgs args{Tensor(&x, {1}, DataType::kFloat32, cpu),
                             Tensor(&y, {1}, DataType::kFloat32, cpu)};
    const auto &registry = sdk::global_registry();
    auto retained = current::prepare_square_args(ctx, args);
    if (retained.provider_id() != primary) return 3;
    auto plan = registry.prepare_for<contracts::Square>(ctx, args, {}, sdk::Use::Immediate);
    plan.call(ctx, args);
    if (y != 9) return 2;
    // Same shape, layout and device. The FP32 decision must not be
    // considered for FP64, even when the FP32 variant won.
    double input = 16777217, output = 0;
    current::SquareArgs wide{Tensor(&input, {1}, DataType::kFloat64, cpu),
                             Tensor(&output, {1}, DataType::kFloat64, cpu)};
    auto other = registry.prepare_for<contracts::Square>(ctx, wide, {}, sdk::Use::Immediate);
    if (other.provider_id() != primary) return 4;
    other.call(ctx, wide);
    if (output != input * input) return 5;
    // An explicit choice takes priority even with a tuned winner installed.
    auto forced = registry.prepare_for<contracts::Square>(
        ctx, args, {}, sdk::Use::Immediate, Policy{primary});
    if (forced.provider_id() != primary) return 6;
    try {
      (void)registry.prepare_for<contracts::Square>(
          ctx, wide, {}, sdk::Use::Immediate, Policy{variant_id});
      return 7;
    } catch (const std::invalid_argument &) {}
    // Scripted durations test the offline decision workflow deterministically.
    // Never report these numbers as a measured speedup.
    std::cout << R"({"result":"9","elapsed_ns":)"
              << (plan.provider_id() == variant_id ? 1 : 2) << "}\n";
    return 0;
  }
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
#ifdef VARIANT_ONLY
  const Device cpu(Device::Type::kCpu, 0);
  const Context ctx(cpu);
  float x = -3, y = 0;
  contracts::Square::Args args{Tensor(&x, {1}, DataType::kFloat32, cpu),
                               Tensor(&y, {1}, DataType::kFloat32, cpu)};
  if (registry.provider_ids<contracts::Square>().size() != 1 ||
      registry.can_prepare<contracts::Square>(ctx, args, {}))
    throw std::runtime_error("consumer inherited another target's selection");
  registry.prepare<contracts::Square>(ctx, args, {}, Policy{local_variant})
      .call(ctx, args);
  if (y != 9)
    throw std::runtime_error("explicit-only provider failed");
#else
  check(registry, local_primary, local_variant);
#endif
  check(sdk::global_registry(), primary, variant_id);
}
