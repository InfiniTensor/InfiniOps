#include <infini/ops/build_config.h>
#include <infini/ops/contracts/softmax.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#include "fixture.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Softmax;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{0, -1, 99, 1, 2, 99};
  auto [initial, input, moved_input, out, moved_out] = UnaryStorage(values);
  const auto x = UnaryStorage::view(input, original.device), y = UnaryStorage::view(out, original.device);
  const auto u = UnaryStorage::view(moved_input, original.device), v = UnaryStorage::view(moved_out, original.device);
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
  report_bits(expected);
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
  verify_reduced_bits(context, dtype, values, expected, "Softmax changed reduced-precision intermediate rounding",
                      [&](const Tensor &x, const Tensor &y) { functional::softmax(context, x, y, {-1}); });
}
} // namespace

int main() {
  return run_rebind_component<Contract>(
      "nvidia.cuda.softmax", "lm.native.nvidia.softmax.0:",
      "unexpected NVIDIA Softmax provider",
      "NVIDIA_SOFTMAX_SHARED_AND_GRAPH_PASS", [](Context &original, Context &rebound) {
        verify_graph(original, rebound);
        verify_grid_and_empty(original);
        verify_reduced(original, DataType::kFloat16, {0x0000, 0x3c00, 0x4000}, {0x2dc4, 0x33d5, 0x3952});
        verify_reduced(original, DataType::kBFloat16, {0x0000, 0x3f80, 0x4000}, {0x3db9, 0x3e7a, 0x3f2a});
      });
}
