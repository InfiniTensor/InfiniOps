#include <infini/ops/build_config.h>
#include <infini/ops/contracts/sigmoid.h>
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
using Contract = contracts::Sigmoid;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{-2, -0.F, 99, 1, 2, 99};
  const std::vector<float> initial(values.size(), -37.F);
  Buffer input(values), rebound_input(values), out(initial), rebound_out(initial);
  const auto view = [&](const Buffer &data) {
    return Tensor(data.data.get(), {2, 2}, DataType::kFloat32, original.device, {3, 1});
  };
  const auto x = view(input), y = view(out);
  const auto u = view(rebound_input), v = view(rebound_out);
  auto plan = functional::prepare_sigmoid(original, x, y, {});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "Sigmoid capture or workspace policy changed");
  require(!sdk::global_registry().can_prepare<Contract>(original, {x, x}, {}),
          "modern Sigmoid admitted aliased storage");
  plan.run(original, {x, y});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(original.stream)));
  const auto expected = out.read();
  require(expected[2] == -37 && expected[5] == -37 && expected[1] == .5F,
          "Sigmoid changed strides, guards, or the zero value");
  for (const auto i : {0, 1, 3, 4})
    require(std::abs(expected[i] - 1.0 / (1.0 + std::exp(-values[i]))) < 1e-6,
            "Sigmoid disagrees with the independent scalar value");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_single_kernel_graph(stream, rebound_out, initial, expected,
                             [&] { plan.run(rebound, {u, v}); });
  require(input.read() == values && rebound_input.read() == values, "Sigmoid modified a disjoint input");

#if INFINIOPS_ENABLE_LM_COMPAT
  // Fixed InfiniLM submits the same gate view as input and output.
  const auto config = Sigmoid::DefaultConfig(original.device.type());
  require(config.implementation_index() == 0 && Sigmoid::CanMake(config, x, x),
          "legacy Sigmoid lost its in-place gate route");
  auto legacy = Sigmoid::Make(config, x, x);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy Sigmoid capture or workspace policy changed");
  Handle handle;
  handle.set_stream(rebound.stream);
  auto in_place_expected = expected;
  in_place_expected[2] = values[2];
  in_place_expected[5] = values[5];
  Sigmoid::Call(handle, config, u, u);
  checked(cudaStreamSynchronize(stream));
  require(rebound_input.read() == in_place_expected, "legacy in-place Call disagrees with eager output");
  rebound_input.reset(values);
  verify_single_kernel_graph(stream, rebound_input, values, in_place_expected,
                             [&] { (*legacy)(handle, u, u); });
#endif
  std::cout << "BITS";
  for (float member : expected) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &member, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void verify_reduced(const Context &context, DataType dtype,
                    const std::vector<std::uint16_t> &values,
                    const std::vector<std::uint16_t> &expected) {
  auto input = testing::nvidia_suite::buffer(values);
  const std::vector<std::uint16_t> init(values.size(), 0x5555);
  auto output = testing::nvidia_suite::buffer(init);
  const Tensor x(input.get(), {values.size()}, dtype, context.device);
  const Tensor y(output.get(), {values.size()}, dtype, context.device);
  functional::sigmoid(context, x, y, {});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  std::vector<std::uint16_t> result(values.size());
  testing::nvidia_suite::download(output.get(), result);
  require(result == expected, "Sigmoid reduced-precision rounding changed");
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.sigmoid.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.sigmoid";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA Sigmoid provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    verify_reduced(original, DataType::kFloat16, {0xc000, 0x8000, 0x3c00, 0x7c00, 0xfc00},
                   {0x2fa1, 0x3800, 0x39d9, 0x3c00, 0x0000});
    verify_reduced(original, DataType::kBFloat16, {0xc000, 0x8000, 0x3f80, 0x7f80, 0xff80},
                   {0x3df4, 0x3f00, 0x3f3b, 0x3f80, 0x0000});
    std::cout << "NVIDIA_SIGMOID_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
