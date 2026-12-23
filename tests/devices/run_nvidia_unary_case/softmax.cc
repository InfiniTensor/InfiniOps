#include <infini/ops/build_config.h>
#include <infini/ops/contracts/softmax.h>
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
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Softmax;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{0, -1, 99, 1, 2, 99};
  const std::vector<float> initial(values.size(), -37.F);
  Buffer input(values), moved_input(values), out(initial), moved_out(initial);
  const auto view = [&](const Buffer &storage) {
    return Tensor(storage.data.get(), {2, 2}, DataType::kFloat32, original.device, {3, 1});
  };
  const auto x = view(input), y = view(out);
  const auto u = view(moved_input), v = view(moved_out);
  constexpr std::int64_t dim = -2;
  auto plan = functional::prepare_softmax(original, x, y, {dim});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "Softmax changed capture or workspace policy");
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Contract>(original, {x, x}, {dim}),
          "modern Softmax admitted aliased storage");
  require(!registry.can_prepare<Contract>(original, {x, y}, {-3}),
          "modern Softmax admitted an invalid negative axis");
  plan.run(original, {x, y});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(original.stream)));
  const auto expected = out.read();
  require(expected[2] == -37 && expected[5] == -37, "Softmax changed the row padding");
  for (std::size_t col = 0; col < 2; ++col) {
    const double total = std::exp(values[col]) + std::exp(values[col + 3]);
    for (const auto row : {std::size_t{0}, std::size_t{3}})
      require(std::abs(expected[col + row] - std::exp(values[col + row]) / total) < 1e-6,
              "Softmax disagrees with the independent axis reference");
  }
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_single_kernel_graph(stream, moved_out, initial, expected, [&] { plan.run(rebound, {u, v}); });
  require(input.read() == values && moved_input.read() == values, "Softmax modified a disjoint input");
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Softmax::DefaultConfig(original.device.type());
  const std::optional<DataType> dtype{DataType::kFloat32};
  require(config.implementation_index() == 0 && Softmax::CanMake(config, x, dim, dtype, x),
          "legacy Softmax lost its in-place attention route");
  auto legacy = Softmax::Make(config, x, dim, dtype, x);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy Softmax changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  auto in_place_expected = expected;
  in_place_expected[2] = values[2];
  in_place_expected[5] = values[5];
  Softmax::Call(handle, config, u, dim, std::optional<DataType>{}, u);
  checked(cudaStreamSynchronize(stream));
  require(moved_input.read() == in_place_expected, "legacy in-place Softmax disagrees with eager output");
  moved_input.reset(values);
  verify_single_kernel_graph(stream, moved_input, values, in_place_expected,
                             [&] { (*legacy)(handle, u, dim, dtype, u); });
#endif
  std::cout << "BITS";
  for (float value : expected) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void verify_grid_and_empty(const Context &context) {
  constexpr std::size_t rows = 65536;
  Buffer input(std::vector<float>(rows, 1.F)), out(std::vector<float>(rows, -37.F));
  Tensor x(input.data.get(), {rows, 1}, DataType::kFloat32, context.device);
  Tensor y(out.data.get(), {rows, 1}, DataType::kFloat32, context.device);
  functional::softmax(context, x, y, {-1});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  require(out.read() == std::vector<float>(rows, 1.F), "Softmax did not cover the two-dimensional launch grid");
  Tensor empty_x(input.data.get(), {rows, 0}, DataType::kFloat32, context.device);
  Tensor empty_y(out.data.get(), {rows, 0}, DataType::kFloat32, context.device);
  functional::softmax(context, empty_x, empty_y, {-1});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  require(out.read() == std::vector<float>(rows, 1.F), "empty Softmax modified the output");
}

void verify_reduced(const Context &context, DataType dtype,
                    const std::vector<std::uint16_t> &values,
                    const std::vector<std::uint16_t> &expected) {
  auto first = testing::nvidia_suite::buffer(values);
  const std::vector<std::uint16_t> init(values.size(), 0x5555);
  auto second = testing::nvidia_suite::buffer(init);
  Tensor x(first.get(), {values.size()}, dtype, context.device);
  Tensor y(second.get(), {values.size()}, dtype, context.device);
  functional::softmax(context, x, y, {-1});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  std::vector<std::uint16_t> result(values.size());
  testing::nvidia_suite::download(second.get(), result);
  require(result == expected, "Softmax changed reduced-precision intermediate rounding");
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.softmax.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.softmax";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA Softmax provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    verify_grid_and_empty(original);
    verify_reduced(original, DataType::kFloat16, {0x0000, 0x3c00, 0x4000}, {0x2dc4, 0x33d5, 0x3952});
    verify_reduced(original, DataType::kBFloat16, {0x0000, 0x3f80, 0x4000}, {0x3db9, 0x3e7a, 0x3f2a});
    std::cout << "NVIDIA_SOFTMAX_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
