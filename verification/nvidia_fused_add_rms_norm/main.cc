#include <infini/ops/build_config.h>
#include <infini/ops/contracts/fused_add_rms_norm.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::FusedAddRmsNorm;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> initial{1, -1, 99, 2, -2, 99, 0, 0, 77, 0, 0, 77};
  const std::vector<float> expected{2, -3, 99, 2, -3, 99, 1, -1, 77, 2, -2, 77};
  Buffer eager(initial), moved(initial), weight({2, 3});
  const auto operands = [&](const Buffer &buffer) {
    auto *data = static_cast<float *>(buffer.data.get());
    return Contract::Args{
        Tensor(data, {2, 2}, DataType::kFloat32, original.device, {3, 1}),
        Tensor(data + 6, {2, 2}, DataType::kFloat32, original.device, {3, 1}),
        Tensor(weight.data.get(), {2}, DataType::kFloat32, original.device)};
  };
  const auto first = operands(eager), second = operands(moved);
  auto plan = functional::prepare_fused_add_rms_norm(
      original, first.input, first.residual, first.weight, {0.F});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "fused residual RMS changed capture or workspace policy");
  for (auto invalid : {Contract::Args{second.input, second.input, second.weight},
                       Contract::Args{second.input, second.residual, std::nullopt}}) {
    bool rejected = false;
    try {
      plan.run(rebound, invalid);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected && moved.read() == initial,
            "invalid fused residual RMS binding wrote to an operand");
  }
  plan.run(original, first);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(original.stream)));
  require(eager.read() == expected, "fused residual RMS changed values or guard storage");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_single_kernel_graph(stream, moved, initial, expected, [&] { plan.run(rebound, second); });

#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = FusedAddRmsNorm::DefaultConfig(original.device.type());
  require(config.implementation_index() == 0 &&
              FusedAddRmsNorm::CanMake(config, first.input, first.residual, first.weight, 0.F),
          "legacy fused residual RMS changed slot or support");
  auto legacy = FusedAddRmsNorm::Make(config, first.input, first.residual, first.weight, 0.F);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy fused residual RMS changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_single_kernel_graph(stream, moved, initial, expected, [&] {
    (*legacy)(handle, second.input, second.residual, second.weight, 0.F);
  });
  moved.reset(initial);
  FusedAddRmsNorm::Call(handle, config, second.input, second.residual, second.weight, 0.F);
  checked(cudaStreamSynchronize(stream));
  require(moved.read() == expected, "legacy eager fused residual RMS changed a mutation or guard");
#endif
  require(weight.read() == std::vector<float>{2, 3}, "fused residual RMS modified the weight");
  std::cout << "BITS";
  for (float element : eager.read()) {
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
    const auto id = std::string("lm.native.nvidia.fused_add_rms_norm.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.fused_add_rms_norm";
#endif
    const auto &registry = sdk::global_registry();
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA fused residual RMS provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    std::cout << "NVIDIA_FUSED_ADD_RMS_NORM_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
