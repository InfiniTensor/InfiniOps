#include <infini/ops/build_config.h>
#include <infini/ops/contracts/silu.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using testing::nvidia_suite::buffer;
using testing::nvidia_suite::download;
using Contract = contracts::Silu;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{-2, -0.F, 99, 1, 2, 99};
  const std::vector<float> initial(6, -37.F);
  Buffer input(values), moved(values), out(initial), out_moved(initial);
  const auto view = [&](const Buffer &data) {
    return Tensor(data.data.get(), {2, 2}, DataType::kFloat32, original.device, {3, 1});
  };
  const auto x = view(input), y = view(out);
  const auto u = view(moved), v = view(out_moved);
  auto plan = functional::prepare_silu(original, x, y, {});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "SiLU prepared capture or workspace policy changed");
  require(!sdk::global_registry().can_prepare<Contract>(original, {x, x}, {}),
          "NVIDIA SiLU unexpectedly admitted exact output alias");
  plan.run(original, {x, y});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(original.stream)));
  const auto expected = out.read();
  require(expected[2] == -37 && expected[5] == -37 && std::signbit(expected[1]),
          "SiLU changed strides, guards, or the sign of zero");
  for (const auto i : {0, 1, 3, 4})
    require(std::abs(expected[i] - values[i] / (1.0 + std::exp(-values[i]))) < 1e-6,
            "SiLU disagrees with the independent scalar value");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_single_kernel_graph(stream, out_moved, initial, expected, [&] { plan.run(rebound, {u, v}); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Silu::DefaultConfig(original.device.type());
  require(config.implementation_index() == 0 && Silu::CanMake(config, x, y),
          "legacy SiLU slot or supported metadata changed");
  auto legacy = Silu::Make(config, x, y);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy SiLU capture or workspace policy changed");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_single_kernel_graph(stream, out_moved, initial, expected, [&] { (*legacy)(handle, u, v); });
#endif
  require(input.read() == values && moved.read() == values, "SiLU changed a disjoint input");
  std::cout << "BITS";
  for (float member : expected) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &member, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void verify_reduced(const Context &context, DataType type,
                    const std::vector<std::uint16_t> &values,
                    const std::vector<std::uint16_t> &expected) {
  auto input = buffer(values);
  const std::vector<std::uint16_t> init(values.size(), 0x5555);
  auto output = buffer(init);
  const Tensor x(input.get(), {values.size()}, type, context.device);
  const Tensor y(output.get(), {values.size()}, type, context.device);
  functional::silu(context, x, y, {});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  std::vector<std::uint16_t> result(values.size());
  download(output.get(), result);
  require(expected == result, "SiLU reduced-precision rounding changed");
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.silu.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.silu";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA unary SiLU provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    verify_reduced(original, DataType::kFloat16, {0x0000, 0x8000, 0x3c00, 0xc000},
                   {0x0000, 0x8000, 0x39d9, 0xb3a1});
    verify_reduced(original, DataType::kBFloat16, {0x0000, 0x8000, 0x3f80, 0xc000},
                   {0x0000, 0x8000, 0x3f3b, 0xbe74});
    std::cout << "NVIDIA_UNARY_SILU_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
