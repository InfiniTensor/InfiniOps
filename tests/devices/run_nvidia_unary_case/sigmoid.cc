#include <infini/ops/build_config.h>
#include <infini/ops/contracts/sigmoid.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#include "fixture.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Sigmoid;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{-2, -0.F, 99, 1, 2, 99};
  auto [initial, input, moved_input, out, moved_out] = UnaryStorage(values);
  const auto x = UnaryStorage::view(input, original.device), y = UnaryStorage::view(out, original.device);
  const auto u = UnaryStorage::view(moved_input, original.device), v = UnaryStorage::view(moved_out, original.device);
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
  verify_single_kernel_graph(stream, moved_out, initial, expected,
                             [&] { plan.run(rebound, {u, v}); });
  require(input.read() == values && moved_input.read() == values, "Sigmoid modified a disjoint input");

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
  require(moved_input.read() == in_place_expected, "legacy in-place Call disagrees with eager output");
  moved_input.reset(values);
  verify_single_kernel_graph(stream, moved_input, values, in_place_expected,
                             [&] { (*legacy)(handle, u, u); });
#endif
  report_bits(expected);
}

void verify_reduced(const Context &context, DataType dtype,
                    const std::vector<std::uint16_t> &values,
                    const std::vector<std::uint16_t> &expected) {
  verify_reduced_bits(context, dtype, values, expected, "Sigmoid reduced-precision rounding changed",
                      [&](const Tensor &x, const Tensor &y) { functional::sigmoid(context, x, y, {}); });
}
} // namespace

int main() {
  return run_rebind_component<Contract>(
      "nvidia.cuda.sigmoid", "lm.native.nvidia.sigmoid.0:",
      "unexpected NVIDIA Sigmoid provider",
      "NVIDIA_SIGMOID_SHARED_AND_GRAPH_PASS", [](Context &original, Context &rebound) {
        verify_graph(original, rebound);
        verify_reduced(original, DataType::kFloat16, {0xc000, 0x8000, 0x3c00, 0x7c00, 0xfc00},
                       {0x2fa1, 0x3800, 0x39d9, 0x3c00, 0x0000});
        verify_reduced(original, DataType::kBFloat16, {0xc000, 0x8000, 0x3f80, 0x7f80, 0xff80},
                       {0x3df4, 0x3f00, 0x3f3b, 0x3f80, 0x0000});
      });
}
