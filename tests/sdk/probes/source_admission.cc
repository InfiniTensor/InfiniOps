#include <infini/ops/contracts/square.h>
#include <infini/ops/local_providers.h>
#include <stdexcept>

using namespace infini::ops;

static void check(const sdk::Registry &registry) {
  const Device cpu(Device::Type::kCpu, 0);
  const Context ctx(cpu);
  float x[] = {2, -3}, y[] = {0, 0};
  auto bind = [&](float *data) { return Tensor(data, {2}, DataType::kFloat32, cpu); };
  auto plan = registry.prepare<contracts::Square>(ctx, {bind(x), bind(y)}, {});
  if (plan.provider_id() != "example.cpu.square.strided")
    throw std::runtime_error("candidate changed default");
  plan.call(ctx, {bind(x), bind(y)});
  plan.call(ctx, {bind(y), bind(x)});
  if (x[0] != 16 || x[1] != 81)
    throw std::runtime_error("incorrect rebinding");
  auto variant = registry.prepare<contracts::Square>(
      ctx, {bind(x), bind(y)}, {}, Policy{"example.cpu.square.contiguous"});
  variant.call(ctx, {bind(x), bind(y)});
  if (y[0] != 256 || y[1] != 6561)
    throw std::runtime_error("incorrect variant output");
}

int main() {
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
  registry.prepare<contracts::Square>(ctx, args, {}, Policy{"example.cpu.square.contiguous"})
      .call(ctx, args);
  if (y != 9)
    throw std::runtime_error("explicit-only provider failed");
#else
  check(registry);
#endif
  check(sdk::global_registry());
}
