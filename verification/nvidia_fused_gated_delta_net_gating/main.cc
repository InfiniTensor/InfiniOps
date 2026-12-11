#include <infini/ops/build_config.h>
#include <infini/ops/contracts/fused_gated_delta_net_gating.h>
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
using Contract = contracts::FusedGatedDeltaNetGating;
using Values = std::vector<float>;

struct Bindings {
  explicit Bindings(Device device)
      : args{Tensor(a_log.data.get(), {2}, DataType::kFloat32, device),
             Tensor(a.data.get(), {1, 1, 2}, DataType::kFloat32, device),
             Tensor(b.data.get(), {1, 1, 2}, DataType::kFloat32, device),
             Tensor(dt_bias.data.get(), {2}, DataType::kFloat32, device),
             Tensor(g.data.get(), {1, 1, 2}, DataType::kFloat32, device),
             Tensor(beta.data.get(), {1, 1, 2}, DataType::kFloat32, device)} {}

  const Values initial_g{-37, -37, 93}, initial_beta{-37, -37, 94};
  Buffer a_log{{0, 0, 91}}, a{{2, 4, 92}}, b{{0, 0, 95}}, dt_bias{{0, 0, 96}};
  Buffer g{initial_g}, beta{initial_beta};
  Contract::Args args;
};

template <class Invoke>
void verify_live_graph(cudaStream_t stream, Bindings &bindings, Invoke invoke) {
  bindings.g.reset(bindings.initial_g);
  bindings.beta.reset(bindings.initial_beta);
  Graph graph;
  capture_kernel_graph(graph, stream, 1, invoke);
  const auto replay = [&](const Values &input, const Values &bias, const Values &expected) {
    bindings.a.reset(input);
    bindings.dt_bias.reset(bias);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    require(bindings.g.read() == expected && bindings.beta.read() == Values{0.5F, 0.5F, 94},
            "delta gating changed live input, output, or guard storage");
    require(bindings.a.read() == input && bindings.dt_bias.read() == bias &&
                bindings.a_log.read() == Values{0, 0, 91} && bindings.b.read() == Values{0, 0, 95},
            "delta gating modified a read-only operand");
  };
  replay({2, 4, 92}, {0, 0, 96}, {-2, -4, 93});
  replay({4, 2, 92}, {1, 4, 96}, {-5, -6, 93});
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  const Contract::Attrs attrs{1.0F, 0.0F};
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(original, first.args, attrs);
  require(plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed delta gating changed capture or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_live_graph(stream, moved, [&] { plan.run(rebound, moved.args); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto &a = first.args;
  const auto &b = moved.args;
  const auto config = FusedGatedDeltaNetGating::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(FusedGatedDeltaNetGating::CanMake(config, a.a_log, a.a, a.b, a.dt_bias, attrs.beta,
                                         attrs.threshold, a.g, a.beta_output) &&
              FusedGatedDeltaNetGating::CanMake(slot, a.a_log, a.a, a.b, a.dt_bias, attrs.beta,
                                               attrs.threshold, a.g, a.beta_output),
          "legacy delta gating changed default or slot-zero support");
  auto legacy = FusedGatedDeltaNetGating::Make(slot, a.a_log, a.a, a.b, a.dt_bias, attrs.beta,
                                               attrs.threshold, a.g, a.beta_output);
  require(legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
          "legacy delta gating changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_live_graph(stream, moved, [&] {
    (*legacy)(handle, b.a_log, b.a, b.b, b.dt_bias, attrs.beta, attrs.threshold, b.g, b.beta_output);
  });
  bool rejected = false;
  try {
    (*legacy)(handle, b.a_log, b.a, b.b, b.dt_bias, attrs.beta, -0.0F, b.g, b.beta_output);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "legacy delta gating must reject an attribute representation change");
  moved.g.reset(moved.initial_g);
  moved.beta.reset(moved.initial_beta);
  FusedGatedDeltaNetGating::Call(handle, config, b.a_log, b.a, b.b, b.dt_bias, attrs.beta,
                                 attrs.threshold, b.g, b.beta_output);
  checked(cudaStreamSynchronize(stream));
  require(moved.g.read() == Values{-5, -6, 93} && moved.beta.read() == Values{0.5F, 0.5F, 94},
          "legacy delta gating Call changed its outputs");
#endif
  require(first.g.read() == first.initial_g && first.beta.read() == first.initial_beta,
          "delta gating graph wrote to its original binding");
  for (const auto *output : {&moved.g, &moved.beta}) {
    std::cout << "BITS";
    for (auto value : output->read()) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      std::cout << ' ' << std::hex << bits;
    }
    std::cout << std::dec << '\n';
  }
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.fused_gated_delta_net_gating.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.fused_gated_delta_net_gating";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA delta gating provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_FUSED_GATED_DELTA_NET_GATING_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
