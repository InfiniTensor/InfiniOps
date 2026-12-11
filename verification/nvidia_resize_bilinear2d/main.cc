#include <infini/ops/build_config.h>
#include <infini/ops/contracts/resize_bilinear2d.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::ResizeBilinear2d;
using Values = std::vector<float>;

struct Bindings {
  explicit Bindings(Device device)
      : args{Tensor(input.data.get(), {1, 1, 2, 2}, DataType::kFloat32, device, {8, 8, 4, 2}),
             Tensor(out.data.get(), {1, 1, 3, 3}, DataType::kFloat32, device)} {}

  const Values initial_out{-37, -37, -37, -37, -37, -37, -37, -37, -37, 89};
  Buffer input{{0, 90, 2, 91, 4, 92, 6, 93}}, out{initial_out};
  Contract::Args args;
};

template <class Invoke>
void verify_live_graph(cudaStream_t stream, Bindings &moved, Invoke invoke) {
  Graph graph;
  capture_kernel_graph(graph, stream, 1, invoke);
  const auto replay = [&](const Values &input, const Values &expected) {
    moved.input.reset(input);
    moved.out.reset(moved.initial_out);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    require(moved.out.read() == expected && moved.input.read() == input,
            "resize graph changed live output, padding, or read-only input");
  };
  replay({0, 90, 2, 91, 4, 92, 6, 93}, {0, 1, 2, 2, 3, 4, 4, 5, 6, 89});
  replay({8, 90, 6, 91, 4, 92, 2, 93}, {8, 7, 6, 6, 5, 4, 4, 3, 2, 89});
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  Contract::Attrs attrs;
  attrs.align_corners = true;
  const auto &registry = sdk::global_registry();
  auto scaled = attrs;
  scaled.scales_h = 1.5;
  require(!registry.can_prepare<Contract>(original, first.args, scaled),
          "typed resize accepted an explicit scale unsupported by the fixed provider");
  auto plan = registry.prepare<Contract>(original, first.args, attrs);
  require(plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed resize changed capture or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_live_graph(stream, moved, [&] { plan.run(rebound, moved.args); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto &a = first.args, &b = moved.args;
  const std::vector<std::int64_t> output_size{3, 3};
  const auto config = UpsampleBilinear2d::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(UpsampleBilinear2d::CanMake(config, a.input, output_size, true, std::nullopt, std::nullopt, a.out) &&
              UpsampleBilinear2d::CanMake(slot, a.input, output_size, true, std::nullopt, std::nullopt, a.out) &&
              !UpsampleBilinear2d::CanMake(slot, a.input, output_size, true, 1.5, std::nullopt, a.out),
          "legacy resize changed default, explicit slot, or scale support");
  auto legacy = UpsampleBilinear2d::Make(slot, a.input, output_size, true, std::nullopt, std::nullopt, a.out);
  require(legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
          "legacy resize changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_live_graph(stream, moved, [&] {
    (*legacy)(handle, b.input, output_size, true, std::nullopt, std::nullopt, b.out);
  });
  bool rejected = false;
  try {
    (*legacy)(handle, b.input, output_size, false, std::nullopt, std::nullopt, b.out);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "legacy resize accepted align_corners mutation after Make");
  const auto expected = moved.out.read();
  moved.out.reset(moved.initial_out);
  UpsampleBilinear2d::Call(handle, config, b.input, output_size, true, std::nullopt, std::nullopt, b.out);
  checked(cudaStreamSynchronize(stream));
  require(moved.out.read() == expected, "legacy resize Call changed the output");
#endif
  require(first.out.read() == first.initial_out, "resize graph wrote to its original output binding");
  std::cout << "BITS";
  for (auto value : moved.out.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.upsample_bilinear2d.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.resize_bilinear2d";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA resize provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_RESIZE_BILINEAR2D_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
