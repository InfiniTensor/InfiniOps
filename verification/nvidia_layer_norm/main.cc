#include <infini/ops/build_config.h>
#include <infini/ops/contracts/layer_norm.h>
#include <infini/ops/testing/layer_norm_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::LayerNorm;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{1, 3, 99, 4, 8, 99};
  const std::vector<float> initial(values.size(), -37.F);
  const std::vector<float> expected{-1.5F, 2.5F, -37.F, -1.5F, 2.5F, -37.F};
  Buffer input(values), moved_input(values), out(initial), moved_out(initial);
  Buffer weight({2, 99, 3}), bias({0.5F, -0.5F});
  const auto view = [&](const Buffer &storage) {
    return Tensor(storage.data.get(), {2, 2}, DataType::kFloat32, original.device, {3, 1});
  };
  const auto x = view(input), y = view(out);
  const auto u = view(moved_input), v = view(moved_out);
  const Tensor w(weight.data.get(), {2}, DataType::kFloat32, original.device, {2});
  const std::optional<Tensor> b{Tensor(bias.data.get(), {2}, DataType::kFloat32, original.device)};
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  auto plan = functional::prepare_layer_norm(original, x, w, b, y, {0.F});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "LayerNorm changed capture or workspace policy");
  bool rejected = false;
  try {
    plan.run(rebound, {u, w, std::nullopt, v});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && moved_out.read() == initial, "removing prepared bias modified the output");
  plan.run(original, {x, w, b, y});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(original.stream)));
  require(out.read() == expected, "prepared LayerNorm disagrees with the reference");
  verify_single_kernel_graph(stream, moved_out, initial, expected,
                             [&] { plan.run(rebound, {u, w, b, v}); });
  require(input.read() == values && moved_input.read() == values, "LayerNorm modified a disjoint input");

  const std::vector<float> alias_expected{-2, 3, 99, -2, 3, 99};
  functional::layer_norm(rebound, u, w, std::nullopt, u, {0.F});
  checked(cudaStreamSynchronize(stream));
  require(moved_input.read() == alias_expected, "modern LayerNorm lost exact input alias support");
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = LayerNorm::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(config.implementation_index() == Config::kAutomaticImplementation &&
              LayerNorm::CanMake(config, x, w, b, 0.F, y) &&
              LayerNorm::CanMake(slot, x, w, b, 0.F, y),
          "legacy LayerNorm changed slot or support");
  auto legacy = LayerNorm::Make(slot, x, w, b, 0.F, y);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy LayerNorm changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  moved_input.reset(values);
  verify_single_kernel_graph(stream, moved_out, initial, expected,
                             [&] { (*legacy)(handle, u, w, b, 0.F, v); });
  LayerNorm::Call(handle, config, u, w, std::optional<Tensor>{}, 0.F, u);
  checked(cudaStreamSynchronize(stream));
  require(moved_input.read() == alias_expected, "legacy LayerNorm lost exact input alias support");
#endif
  std::cout << "BITS";
  for (float element : out.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &element, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.layer_norm.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.layer_norm";
#endif
    const auto &registry = sdk::global_registry();
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA LayerNorm provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    std::cout << "NVIDIA_LAYER_NORM_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
