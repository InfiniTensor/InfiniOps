#include <infini/ops/build_config.h>
#include <infini/ops/contracts/mamba_selective_scan.h>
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
using Contract = contracts::MambaSelectiveScan;
using Values = std::vector<float>;

struct Bindings {
  explicit Bindings(Device device)
      : args{Tensor(out.data.get(), {1, 1, 1}, DataType::kFloat32, device),
             Tensor(x.data.get(), {1, 1, 1}, DataType::kFloat32, device),
             Tensor(dt.data.get(), {1, 1, 1}, DataType::kFloat32, device),
             Tensor(b.data.get(), {1, 1, 1}, DataType::kFloat32, device),
             Tensor(c.data.get(), {1, 1, 1}, DataType::kFloat32, device),
             Tensor(a_log.data.get(), {1, 1}, DataType::kFloat32, device),
             Tensor(d.data.get(), {1}, DataType::kFloat32, device),
             Tensor(gate.data.get(), {1, 1, 1}, DataType::kFloat32, device),
             Tensor(bias.data.get(), {1}, DataType::kFloat32, device),
             Tensor(state.data.get(), {2, 1, 1}, DataType::kFloat32, device)} {}

  const Values initial_out{-37, 91}, initial_state{1, 99, 92};
  Buffer out{initial_out}, x{{2, 93}}, dt{{21, 94}}, b{{1, 95}}, c{{1, 96}};
  Buffer a_log{{-1000, 97}}, d{{0, 98}}, gate{{32, 99}}, bias{{0, 100}}, state{initial_state};
  Contract::Args args;
};

template <class Invoke>
void verify_replay(cudaStream_t stream, Bindings &moved, Invoke invoke) {
  moved.state.reset(moved.initial_state);
  moved.out.reset(moved.initial_out);
  float previous_output = moved.initial_out.front();
  const auto submit = [&](float input, float bias, float expected_state, float expected_out, bool alias) {
    moved.x.reset({input, 93});
    moved.bias.reset({bias, 100});
    const auto &a = moved.args;
    const Contract::Args args{alias ? a.x : a.output, a.x, a.dt, a.b, a.c, a.a_log,
                              a.d, a.gate, a.dt_bias, a.state};
    invoke(args);
    checked(cudaStreamSynchronize(stream));
    require(moved.state.read() == Values{expected_state, 99, 92} &&
                moved.x.read() == Values{alias ? expected_out : input, 93},
            "Mamba scan changed state, alias output, or unused pool storage");
    if (!alias)
      previous_output = expected_out;
    require(moved.out.read() == Values{previous_output, 91} &&
                moved.bias.read() == Values{bias, 100},
            "Mamba scan changed the nonaliased output or a read-only operand");
  };
  // exp(-1000) is zero in FP32 and dt takes the linear softplus branch.
  submit(2, 0, 43, 1376, false);
  submit(3, 1, 109, 3488, false);
  submit(4, 1, 197, 6304, true);
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(original, first.args, {});
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed Mamba scan changed host replay or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_replay(stream, moved, [&](const auto &args) { plan.run(rebound, args); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto &a = first.args;
  const auto config = MambaSelectiveScan::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(MambaSelectiveScan::CanMake(config, a.output, a.x, a.dt, a.b, a.c, a.a_log, a.d, a.gate, a.dt_bias, a.state) &&
              MambaSelectiveScan::CanMake(slot, a.output, a.x, a.dt, a.b, a.c, a.a_log, a.d, a.gate, a.dt_bias, a.state),
          "legacy Mamba scan changed default or slot-zero support");
  auto legacy = MambaSelectiveScan::Make(slot, a.output, a.x, a.dt, a.b, a.c, a.a_log, a.d, a.gate, a.dt_bias, a.state);
  require(!legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
          "legacy Mamba scan changed host replay or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_replay(stream, moved, [&](const auto &b) {
    (*legacy)(handle, b.output, b.x, b.dt, b.b, b.c, b.a_log, b.d, b.gate, b.dt_bias, b.state);
  });
  Bindings direct(rebound.device);
  direct.state.reset({197, 99, 92});
  direct.x.reset({1, 93});
  direct.bias.reset({1, 100});
  const auto &direct_args = direct.args;
  MambaSelectiveScan::Call(handle, config, direct_args.output, direct_args.x, direct_args.dt, direct_args.b, direct_args.c,
                           direct_args.a_log, direct_args.d, direct_args.gate, direct_args.dt_bias, direct_args.state);
  checked(cudaStreamSynchronize(stream));
  require(direct.state.read() == Values{219, 99, 92} && direct.out.read() == Values{7008, 91},
          "legacy Mamba scan Call changed the retained state or output");
#endif
  require(first.out.read() == first.initial_out && first.state.read() == first.initial_state,
          "Mamba scan wrote to its original binding");
  std::cout << "BITS";
  for (const auto &data : {moved.x.read(), moved.state.read(), moved.out.read()}) {
    for (auto value : data) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      std::cout << ' ' << std::hex << bits;
    }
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
    const auto id = std::string("lm.native.nvidia.mamba_selective_scan.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.mamba_selective_scan";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA Mamba scan provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_MAMBA_SELECTIVE_SCAN_SHARED_AND_HOST_REPLAY_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
