#include <infini/ops/build_config.h>
#include <infini/ops/contracts/silu.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#include "fixture.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Silu;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{-2, -0.F, 99, 1, 2, 99};
  auto [initial, input, moved_input, out, moved_out] = UnaryStorage(values);
  const auto x = UnaryStorage::view(input, original.device), y = UnaryStorage::view(out, original.device);
  const auto u = UnaryStorage::view(moved_input, original.device), v = UnaryStorage::view(moved_out, original.device);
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
  verify_single_kernel_graph(stream, moved_out, initial, expected, [&] { plan.run(rebound, {u, v}); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Silu::DefaultConfig(original.device.type());
  require(config.implementation_index() == 0 && Silu::CanMake(config, x, y),
          "legacy SiLU slot or supported metadata changed");
  auto legacy = Silu::Make(config, x, y);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy SiLU capture or workspace policy changed");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_single_kernel_graph(stream, moved_out, initial, expected, [&] { (*legacy)(handle, u, v); });
#endif
  require(input.read() == values && moved_input.read() == values, "SiLU changed a disjoint input");
  report_bits(expected);
}

void verify_reduced(const Context &context, DataType dtype,
                    const std::vector<std::uint16_t> &values,
                    const std::vector<std::uint16_t> &expected) {
  verify_reduced_bits(context, dtype, values, expected, "SiLU reduced-precision rounding changed",
                      [&](const Tensor &x, const Tensor &y) { functional::silu(context, x, y, {}); });
}
} // namespace

int main() {
  return run_rebind_component<Contract>(
      "nvidia.cuda.silu", "lm.native.nvidia.silu.0:",
      "unexpected NVIDIA unary SiLU provider",
      "NVIDIA_UNARY_SILU_SHARED_AND_GRAPH_PASS", [](Context &original, Context &rebound) {
        verify_graph(original, rebound);
        verify_reduced(original, DataType::kFloat16, {0x0000, 0x8000, 0x3c00, 0xc000},
                       {0x0000, 0x8000, 0x39d9, 0xb3a1});
        verify_reduced(original, DataType::kBFloat16, {0x0000, 0x8000, 0x3f80, 0xc000},
                       {0x0000, 0x8000, 0x3f3b, 0xbe74});
      });
}
