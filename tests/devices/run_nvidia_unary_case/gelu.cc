#include <infini/ops/build_config.h>
#include <infini/ops/contracts/gelu.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#include "fixture.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Gelu;

void verify_graph(const Context &original, const Context &rebound, bool tanh_approximation) {
  const std::vector<float> values{-2, -0.F, 99, 1, 2, 99};
  auto [initial, input, moved_input, out, moved_out] = UnaryStorage(values);
  const auto x = UnaryStorage::view(input, original.device), y = UnaryStorage::view(out, original.device);
  const auto u = UnaryStorage::view(moved_input, original.device), v = UnaryStorage::view(moved_out, original.device);
  const Contract::Attrs attrs{tanh_approximation};
  auto plan = functional::prepare_gelu(original, x, y, attrs);
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "GELU capture or workspace policy changed");
  plan.run(original, {x, y});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(original.stream)));
  const auto expected = out.read();
  require(expected[2] == -37 && expected[5] == -37 && std::signbit(expected[1]),
          "GELU changed strides, guards, or the sign of zero");
  for (const auto i : {0, 1, 3, 4}) {
    const double value = values[i];
    const double gauss = tanh_approximation
        ? std::tanh(std::sqrt(2.0 / std::acos(-1.0)) * (value + 0.044715 * value * value * value))
        : std::erf(value / std::sqrt(2.0));
    require(std::abs(expected[i] - .5 * value * (1 + gauss)) < 1e-6,
            "GELU disagrees with the independent scalar value");
  }
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_single_kernel_graph(stream, moved_out, initial, expected, [&] { plan.run(rebound, {u, v}); });

#if INFINIOPS_ENABLE_LM_COMPAT
  const std::string mode = tanh_approximation ? "tanh" : "none";
  const auto config = Gelu::DefaultConfig(original.device.type());
  require(config.implementation_index() == 0 && Gelu::CanMake(config, x, mode, y),
          "legacy GELU slot or mode changed");
  Handle handle;
  handle.set_stream(rebound.stream);
  moved_out.reset(initial);
  Gelu::Call(handle, config, u, mode, v);
  checked(cudaStreamSynchronize(stream));
  const auto direct = moved_out.read();
  require(std::memcmp(expected.data(), direct.data(), moved_out.bytes()) == 0,
          "legacy GELU Call disagrees with the modern plan");
  auto legacy = Gelu::Make(config, x, mode, y);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy GELU capture or workspace policy changed");
  verify_single_kernel_graph(stream, moved_out, initial, expected, [&] { (*legacy)(handle, u, mode, v); });
#endif
  require(input.read() == values && moved_input.read() == values, "GELU modified a disjoint input");
  std::cout << "BITS " << tanh_approximation;
  for (float member : expected) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &member, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  return run_rebind_component<Contract>(
      "nvidia.cuda.gelu", "lm.native.nvidia.gelu.0:",
      "unexpected NVIDIA GELU provider",
      "NVIDIA_GELU_SHARED_AND_GRAPH_PASS", [](Context &original, Context &rebound) {
        verify_graph(original, rebound, false);
        verify_graph(original, rebound, true);
      });
}
