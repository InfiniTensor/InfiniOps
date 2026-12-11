#include <infini/ops/build_config.h>
#include <infini/ops/contracts/recurrent_gated_delta_rule.h>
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
using Contract = contracts::RecurrentGatedDeltaRule;
using Values = std::vector<float>;

constexpr std::size_t dimension = 64;
constexpr std::size_t slot_size = dimension * dimension;

Values vector_with_guard(float first, float padding, float guard) {
  Values result(dimension + 1, padding);
  result.front() = first;
  result.back() = guard;
  return result;
}

Values state_with_guard(float slot_zero, float slot_one) {
  Values result(2 * slot_size + 1, 0);
  result.front() = slot_zero;
  result[slot_size] = slot_one;
  result.back() = 91;
  return result;
}

struct Bindings {
  explicit Bindings(Device device)
      : args{Tensor(q.data.get(), {1, 1, 1, dimension}, DataType::kFloat32, device),
             Tensor(k.data.get(), {1, 1, 1, dimension}, DataType::kFloat32, device),
             Tensor(v.data.get(), {1, 1, 1, dimension}, DataType::kFloat32, device),
             Tensor(g.data.get(), {1, 1, 1}, DataType::kFloat32, device),
             Tensor(beta.data.get(), {1, 1, 1}, DataType::kFloat32, device),
             Tensor(state.data.get(), {2, 1, dimension, dimension}, DataType::kFloat32, device),
             Tensor(read_index.get(), {1}, DataType::kInt64, device),
             Tensor(write_index.get(), {1}, DataType::kInt32, device),
             Tensor(out.data.get(), {1, 1, 1, dimension}, DataType::kFloat32, device),
             std::nullopt} {}

  void slots(std::int64_t read, std::int32_t write) {
    checked(cudaMemcpy(read_index.get(), &read, sizeof(read), cudaMemcpyHostToDevice));
    checked(cudaMemcpy(write_index.get(), &write, sizeof(write), cudaMemcpyHostToDevice));
  }

  const Values initial_state = state_with_guard(2, 6);
  const Values initial_out = vector_with_guard(-37, -37, 92);
  Buffer q{vector_with_guard(8, 0, 93)}, k{vector_with_guard(1, 0, 94)};
  Buffer v{vector_with_guard(0, 0, 95)}, g{{0, 96}}, beta{{0.5F, 97}};
  Buffer state{initial_state}, out{initial_out};
  decltype(testing::nvidia_suite::buffer(std::vector<std::int64_t>{1}))
      read_index = testing::nvidia_suite::buffer(std::vector<std::int64_t>{1});
  decltype(testing::nvidia_suite::buffer(std::vector<std::int32_t>{1}))
      write_index = testing::nvidia_suite::buffer(std::vector<std::int32_t>{1});
  Contract::Args args;
};

template <class Invoke>
void verify_host_replay(cudaStream_t stream, Bindings &moved, float invalid_output, Invoke invoke) {
  moved.state.reset(moved.initial_state);
  moved.out.reset(moved.initial_out);
  const auto replay = [&](float input, std::int64_t read, std::int32_t write, float output,
                          float first, float second) {
    const auto value = vector_with_guard(input, 0, 95);
    moved.v.reset(value);
    moved.slots(read, write);
    invoke();
    checked(cudaStreamSynchronize(stream));
    require(moved.out.read() == vector_with_guard(output, 0, 92) &&
                moved.state.read() == state_with_guard(first, second),
            "recurrent delta changed the output or committed state");
    require(moved.v.read() == value && moved.q.read() == vector_with_guard(8, 0, 93) &&
                moved.k.read() == vector_with_guard(1, 0, 94) &&
                moved.g.read() == Values{0, 96} && moved.beta.read() == Values{0.5F, 97},
            "recurrent delta changed read-only data");
  };
  replay(10, 1, 1, 8, 2, 8);
  replay(14, 0, 0, 8, 8, 8);
  replay(20, 1, 1, 14, 8, 14);
  replay(30, -1, 1, invalid_output, 8, 14);
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  const Contract::Attrs attrs{false};
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(original, first.args, attrs);
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed recurrent delta changed host replay or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_host_replay(stream, moved, 14.F, [&] { plan.run(rebound, moved.args); });
  const auto state = moved.state.read(), output = moved.out.read();
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto &a = first.args, &b = moved.args;
  const auto config = RecurrentGatedDeltaRule::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(RecurrentGatedDeltaRule::CanMake(config, a.q, a.k, a.v, a.g, a.beta, a.initial_state,
              a.initial_state_indices, a.final_state_indices, a.out, a.final_state, false) &&
              RecurrentGatedDeltaRule::CanMake(slot, a.q, a.k, a.v, a.g, a.beta, a.initial_state,
              a.initial_state_indices, a.final_state_indices, a.out, a.final_state, false),
          "legacy recurrent delta changed default or slot-zero support");
  auto legacy = RecurrentGatedDeltaRule::Make(slot, a.q, a.k, a.v, a.g, a.beta, a.initial_state,
      a.initial_state_indices, a.final_state_indices, a.out, a.final_state, false);
  require(!legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
          "legacy recurrent delta changed host replay or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_host_replay(stream, moved, 0.F, [&] {
    (*legacy)(handle, b.q, b.k, b.v, b.g, b.beta, b.initial_state,
        b.initial_state_indices, b.final_state_indices, b.out, b.final_state, false);
  });
  bool rejected = false;
  try {
    (*legacy)(handle, b.q, b.k, b.v, b.g, b.beta, b.initial_state,
        b.initial_state_indices, b.final_state_indices, b.out, b.final_state, true);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "legacy recurrent delta accepted a normalization change after preparation");
  moved.out.reset(moved.initial_out);
  RecurrentGatedDeltaRule::Call(handle, config, b.q, b.k, b.v, b.g, b.beta, b.initial_state,
      b.initial_state_indices, b.final_state_indices, b.out, b.final_state, false);
  checked(cudaStreamSynchronize(stream));
  require(moved.out.read() == vector_with_guard(0, 0, 92) &&
              moved.state.read() == state_with_guard(8, 14),
          "legacy recurrent delta Call changed the live invalid-slot behavior");
#endif
  require(first.state.read() == first.initial_state && first.out.read() == first.initial_out,
          "recurrent delta wrote to its original binding");
  std::cout << "BITS";
  for (auto value : {state.front(), state[slot_size], state.back(), output.front(), output.back()}) {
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
    const auto id = std::string("lm.native.nvidia.recurrent_gated_delta_rule.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.recurrent_gated_delta_rule";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA recurrent delta provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_RECURRENT_GATED_DELTA_RULE_SHARED_AND_HOST_REPLAY_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
