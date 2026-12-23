#include <infini/ops/build_config.h>
#include <infini/ops/contracts/moe_fused_gate.h>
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
using Contract = contracts::MoeFusedGate;
using Ids = std::vector<std::int32_t>;

struct Bindings {
  explicit Bindings(Device device)
      : indices_storage(testing::nvidia_suite::buffer(initial_ids)),
        args{Tensor(weights_storage.data.get(), {1, 3}, DataType::kFloat32, device),
             Tensor(indices_storage.get(), {1, 3}, DataType::kInt32, device),
             Tensor(input_storage.data.get(), {1, 8}, DataType::kFloat32, device),
             Tensor(bias_storage.data.get(), {8}, DataType::kFloat32, device)} {}

  Ids read_ids() const {
    auto result = initial_ids;
    testing::nvidia_suite::download(indices_storage.get(), result);
    return result;
  }

  void verify(const Ids &expected) const {
    require(weights_storage.read() == std::vector<float>{1, 1, 1, 92} && read_ids() == expected,
            "MoE gate changed routed weights, shared expert, or guard storage");
  }

  const std::vector<float> initial_weights{-37, -37, -37, 92};
  const Ids initial_ids{-37, -37, -37, 93};
  Buffer weights_storage{initial_weights};
  Buffer input_storage{std::vector<float>(8, 0.F)}, bias_storage{std::vector<float>(8, 0.F)};
  decltype(testing::nvidia_suite::buffer(initial_ids)) indices_storage;
  Contract::Args args;
};

template <class Invoke>
void verify_live_inputs(cudaStream_t stream, Bindings &moved, Invoke invoke) {
  const auto run = [&](const std::vector<float> &bias, const Ids &expected) {
    moved.bias_storage.reset(bias);
    invoke();
    checked(cudaStreamSynchronize(stream));
    moved.verify(expected);
    require(moved.bias_storage.read() == bias && moved.input_storage.read() == std::vector<float>(8, 0.F),
            "MoE gate modified an input");
  };
  run({0, 0, 0, 0, 2, 0, 1, 0}, {4, 6, 8, 93});
  run({0, 2, 0, 1, 0, 0, 0, 0}, {1, 3, 8, 93});
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  const Contract::Attrs attrs{2, 1, 1, 2.0F, true};
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(original, first.args, attrs);
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed MoE gate changed host replay or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_live_inputs(stream, moved, [&] { plan.run(rebound, moved.args); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto &a = first.args;
  const auto &b = moved.args;
  Config slot;
  slot.set_implementation_index(0);
  const auto config = MoeFusedGate::DefaultConfig(original.device.type());
  require(MoeFusedGate::CanMake(config, a.weights, a.indices, a.input, a.bias, 2, 1, 1, 2.0F, true) &&
              MoeFusedGate::CanMake(slot, a.weights, a.indices, a.input, a.bias, 2, 1, 1, 2.0F, true) &&
              !MoeFusedGate::CanMake(slot, a.weights, a.indices, a.input, a.bias, 3, 1, 1, 2.0F, true),
          "legacy MoE gate changed routing support or slot preference");
  auto legacy = MoeFusedGate::Make(slot, a.weights, a.indices, a.input, a.bias, 2, 1, 1, 2.0F, true);
  require(!legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
          "legacy MoE gate changed host replay or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_live_inputs(stream, moved, [&] {
    (*legacy)(handle, b.weights, b.indices, b.input, b.bias, 2, 1, 1, 2.0F, true);
  });
  MoeFusedGate::Call(handle, config, b.weights, b.indices, b.input, b.bias, 2, 1, 1, 2.0F, true);
  checked(cudaStreamSynchronize(stream));
  moved.verify({1, 3, 8, 93});
#endif
  require(first.weights_storage.read() == first.initial_weights && first.read_ids() == first.initial_ids,
          "MoE gate modified obsolete buffers");
  std::cout << "BITS";
  for (auto value : moved.weights_storage.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec;
  for (auto id : moved.read_ids())
    std::cout << ' ' << id;
  std::cout << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.moe_fused_gate.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.moe_fused_gate";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA grouped MoE gate provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_MOE_FUSED_GATE_SHARED_AND_HOST_REPLAY_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
