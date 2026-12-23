#include <infini/ops/contracts/silu_and_mul.h>
#include "../ascend_common/device_fixture.h"
#ifdef INFINIOPS_TEST_LEGACY_SILU
#include <infini/ops.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Contract = contracts::SiluAndMul;

void observe_float(const Buffer<float> &output, const std::vector<float> &input, bool padded) {
  const auto values = output.read();
  const auto stride = padded ? 3 : 2;
  std::cout << "BITS";
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto row = i / stride;
    const auto col = i % stride;
    const auto gate = col < 2 ? input[row * 4 + col] : 0.0f;
    const auto expected = col < 2 ? gate / (1.0 + std::exp(-gate)) * input[row * 4 + col + 2] : -37.0;
    require(std::abs(values[i] - expected) < 3e-5, "SwiGlu output or padding differs");
    uint32_t bits;
    std::memcpy(&bits, &values[i], sizeof(bits));
    std::cout << ' ' << std::hex << bits << std::dec;
  }
  std::cout << '\n';
}

void modern(Device device, rt::Stream first_stream, rt::Stream second_stream) {
  const std::vector<float> a{1, -2, 3, 4, -1, 2, -3, 4}, b{2, 1, 5, 6, 0, -3, -2, 3};
  const std::vector<float> poison(4, -37.0f);
  Buffer<float> first(first_stream, a), second(second_stream, b);
  Buffer<float> out(first_stream, poison), next(second_stream, poison);
  const auto type = DataType::kFloat32;
  const auto x = first.view(device, {2, 4}, type), y = second.view(device, {2, 4}, type);
  auto u = out.view(device, {2, 2}, type);
  const auto v = next.view(device, {2, 2}, type);
  const Tensor padded(u.data(), {2, 2}, type, device, {3, 1});
  Context ctx(device), rebound(device);
  ctx.stream = first_stream;
  rebound.stream = second_stream;
  const auto &registry = sdk::global_registry();
  require(registry.provider_ids<Contract>(device.type()) == std::vector<std::string>{
              std::string("pilot.ascend.silu_and_mul.0:") + Contract::hash},
          "SwiGlu provider identity changed");
  require(!registry.can_prepare<Contract>(Context(device), {x, u}, {}) &&
              !registry.can_prepare<Contract>(ctx, {x, padded}, {}),
          "SwiGlu accepted unsupported stream or padded modern output");
  auto plan = functional::prepare_silu_and_mul(ctx, x, u);
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0, "SwiGlu plan capabilities changed");
  plan.call(ctx, {x, u});
  observe_float(out, a, false);
  plan.call(rebound, {y, v});
  observe_float(next, b, false);
  first.compare(a);
  second.compare(b);
}

#ifdef INFINIOPS_TEST_LEGACY_SILU
void legacy(Device device, rt::Stream stream, bool make) {
  const std::vector<float> a{1, -2, 3, 4, -1, 2, -3, 4}, b{2, 1, 5, 6, 0, -3, -2, 3};
  const std::vector<float> poison(6, -37.0f);
  Buffer<float> first(stream, a), second(stream, b), out(stream, poison), next(stream, poison);
  const auto type = DataType::kFloat32;
  const auto x = first.view(device, {2, 4}, type), y = second.view(device, {2, 4}, type);
  Tensor u(out.view(device, {6}, type).data(), {2, 2}, type, device, {3, 1});
  Tensor v(next.view(device, {6}, type).data(), {2, 2}, type, device, {3, 1});
  Handle handle;
  handle.set_stream(stream);
  const auto config = SiluAndMul::DefaultConfig(device.type());
  require(config.implementation_index() == 0 && SiluAndMul::CanMake(config, x, u),
          "legacy SiLU lost slot 0 or padded output support");
  if (make) {
    auto plan = SiluAndMul::Make(config, x, u);
    require(!plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
            "legacy SiLU plan capabilities changed");
    (*plan)(handle, x, u);
    (*plan)(handle, y, v);
  } else {
    SiluAndMul::Call(handle, config, x, u);
    SiluAndMul::Call(handle, config, y, v);
  }
  observe_float(out, a, true);
  observe_float(next, b, true);
  first.compare(a);
  second.compare(b);
}
#endif
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "pass physical device and execution mode");
    const std::string mode = argv[2];
    const auto device = select_device(std::stoi(argv[1]));
    Stream first, second;
    if (mode == "modern") {
      modern(device, first.value, second.value);
    } else {
#ifdef INFINIOPS_TEST_LEGACY_SILU
      require(mode == "legacy-call" || mode == "legacy-plan", "unknown SiLU execution mode");
      legacy(device, first.value, mode == "legacy-plan");
#else
      throw std::invalid_argument("legacy tests require the dual-interface SDK");
#endif
    }
    std::cout << "PASS ASCEND SILU AND MUL " << mode << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
