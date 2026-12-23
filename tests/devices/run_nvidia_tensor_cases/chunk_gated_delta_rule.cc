#include <infini/ops/build_config.h>
#include <infini/ops/contracts/chunk_gated_delta_rule.h>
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
using Contract = contracts::ChunkGatedDeltaRule;
using Values = std::vector<float>;

constexpr std::size_t dimension = 64;
constexpr std::size_t slot_size = dimension * dimension;
constexpr std::size_t required_bytes = slot_size * sizeof(float);
constexpr std::size_t chunk_size = 64;

Values token_values(float first, float second, float rest, float guard) {
  Values result(2 * dimension + 1, rest);
  result.front() = first;
  result[dimension] = second;
  result.back() = guard;
  return result;
}

Values state_values(float first, float second) {
  Values result(2 * slot_size + 1, 0);
  result.front() = first;
  result[slot_size] = second;
  result.back() = 91;
  return result;
}

struct Bindings {
  explicit Bindings(Device device)
      : args{Tensor(q.data.get(), {1, 2, 1, dimension}, DataType::kFloat32, device),
             Tensor(k.data.get(), {1, 2, 1, dimension}, DataType::kFloat32, device),
             Tensor(v.data.get(), {1, 2, 1, dimension}, DataType::kFloat32, device),
             Tensor(g.data.get(), {1, 2, 1}, DataType::kFloat32, device),
             Tensor(beta.data.get(), {1, 2, 1}, DataType::kFloat32, device),
             Tensor(state.data.get(), {2, 1, dimension, dimension}, DataType::kFloat32, device),
             Tensor(bounds.get(), {2}, DataType::kInt64, device),
             Tensor(read_index.get(), {1}, DataType::kInt32, device),
             Tensor(write_index.get(), {1}, DataType::kInt64, device),
             Tensor(out.data.get(), {1, 2, 1, dimension}, DataType::kFloat32, device),
             std::nullopt} {}

  void indices(std::int64_t end, std::int32_t read, std::int64_t write) {
    const std::int64_t range[] = {0, end};
    checked(cudaMemcpy(bounds.get(), range, sizeof(range), cudaMemcpyHostToDevice));
    checked(cudaMemcpy(read_index.get(), &read, sizeof(read), cudaMemcpyHostToDevice));
    checked(cudaMemcpy(write_index.get(), &write, sizeof(write), cudaMemcpyHostToDevice));
  }

  const Values initial_state = state_values(2, 6);
  const Values initial_out = token_values(-37, -37, -37, 92);
  const Values initial_scratch = Values(slot_size + 1, 98);
  Buffer q{token_values(8, 8, 0, 93)}, k{token_values(1, 1, 0, 94)};
  Buffer v{token_values(0, 0, 0, 95)}, g{{0, 0, 96}}, beta{{0.5F, 0.5F, 97}};
  Buffer state{initial_state}, out{initial_out}, scratch{initial_scratch};
  decltype(testing::nvidia_suite::buffer(std::vector<std::int64_t>{}))
      bounds = testing::nvidia_suite::buffer(std::vector<std::int64_t>{0, 2}),
      write_index = testing::nvidia_suite::buffer(std::vector<std::int64_t>{1});
  decltype(testing::nvidia_suite::buffer(std::vector<std::int32_t>{}))
      read_index = testing::nvidia_suite::buffer(std::vector<std::int32_t>{1});
  Contract::Args args;
};

template <class Invoke>
void verify_rejected_workspace(Bindings &moved, Invoke invoke) {
  bool rejected = false;
  try {
    invoke();
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && moved.state.read() == moved.initial_state &&
              moved.out.read() == moved.initial_out && moved.scratch.read() == moved.initial_scratch,
          "short chunk delta workspace failed to reject before writes");
}

template <class Invoke>
void verify_host_replay(cudaStream_t stream, Bindings &moved, Invoke invoke) {
  moved.state.reset(moved.initial_state);
  moved.out.reset(moved.initial_out);
  moved.scratch.reset(moved.initial_scratch);
  const auto replay = [&](const Values &input, std::int64_t end, std::int32_t read,
                          std::int64_t write, const Values &output, const Values &state) {
    moved.v.reset(input);
    moved.indices(end, read, write);
    invoke();
    checked(cudaStreamSynchronize(stream));
    require(moved.out.read() == output && moved.state.read() == state &&
                moved.scratch.read().back() == 98,
            "chunk delta changed state, output, or workspace bounds");
    require(moved.v.read() == input && moved.q.read() == token_values(8, 8, 0, 93) &&
                moved.k.read() == token_values(1, 1, 0, 94) && moved.g.read() == Values{0, 0, 96} &&
                moved.beta.read() == Values{0.5F, 0.5F, 97},
            "chunk delta modified a read-only data buffer");
  };
  replay(token_values(10, 12, 0, 95), 2, 1, 1, token_values(8, 10, 0, 92), state_values(2, 10));
  replay(token_values(14, 16, 0, 95), 1, 0, 0, token_values(8, 10, 0, 92), state_values(8, 10));
  replay(token_values(20, 24, 0, 95), 2, 1, 1, token_values(15, 19.5F, 0, 92), state_values(8, 19.5F));
  const auto previous_workspace = moved.scratch.read();
  replay(token_values(26, 28, 0, 95), 3, 1, 1, token_values(15, 19.5F, 0, 92), state_values(8, 19.5F));
  replay(token_values(30, 32, 0, 95), 2, -1, 1, token_values(15, 19.5F, 0, 92), state_values(8, 19.5F));
  require(moved.scratch.read() == previous_workspace,
          "chunk delta touched workspace for a malformed request");
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  const Contract::Attrs attrs{false, static_cast<std::int64_t>(chunk_size)};
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(original, first.args, attrs);
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == required_bytes,
          "typed chunk delta changed host replay or workspace size");
  Context context = rebound;
  context.workspace = moved.scratch.data.get();
  context.workspace_size_in_bytes = required_bytes - 1;
  verify_rejected_workspace(moved, [&] { plan.run(context, moved.args); });
  context.workspace_size_in_bytes = required_bytes;
  const auto stream = static_cast<cudaStream_t>(context.stream);
  verify_host_replay(stream, moved, [&] { plan.run(context, moved.args); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto &a = first.args, &b = moved.args;
  const auto config = ChunkGatedDeltaRule::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(ChunkGatedDeltaRule::CanMake(config, a.q, a.k, a.v, a.g, a.beta, a.initial_state, a.cu_seqlens,
              a.initial_state_indices, a.final_state_indices, a.out, a.final_state, false, chunk_size) &&
              ChunkGatedDeltaRule::CanMake(slot, a.q, a.k, a.v, a.g, a.beta, a.initial_state, a.cu_seqlens,
              a.initial_state_indices, a.final_state_indices, a.out, a.final_state, false, chunk_size),
          "legacy chunk delta changed default or slot-zero support");
  auto legacy = ChunkGatedDeltaRule::Make(slot, a.q, a.k, a.v, a.g, a.beta, a.initial_state, a.cu_seqlens,
      a.initial_state_indices, a.final_state_indices, a.out, a.final_state, false, chunk_size);
  require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == required_bytes,
          "legacy chunk delta changed host replay or workspace size");
  Handle handle;
  handle.set_stream(context.stream);
  handle.set_workspace(context.workspace);
  handle.set_workspace_size_in_bytes(required_bytes - 1);
  moved.state.reset(moved.initial_state);
  moved.out.reset(moved.initial_out);
  moved.scratch.reset(moved.initial_scratch);
  moved.indices(2, 1, 1);
  const auto run_legacy = [&](std::size_t chunk) {
    (*legacy)(handle, b.q, b.k, b.v, b.g, b.beta, b.initial_state, b.cu_seqlens,
        b.initial_state_indices, b.final_state_indices, b.out, b.final_state, false, chunk);
  };
  verify_rejected_workspace(moved, [&] { run_legacy(chunk_size); });
  handle.set_workspace_size_in_bytes(required_bytes);
  verify_rejected_workspace(moved, [&] { run_legacy(chunk_size * 2); });
  verify_host_replay(stream, moved, [&] { run_legacy(chunk_size); });
  ChunkGatedDeltaRule::Call(handle, config, b.q, b.k, b.v, b.g, b.beta, b.initial_state, b.cu_seqlens,
      b.initial_state_indices, b.final_state_indices, b.out, b.final_state, false, chunk_size);
  checked(cudaStreamSynchronize(stream));
  require(moved.out.read() == token_values(15, 19.5F, 0, 92) && moved.state.read() == state_values(8, 19.5F),
          "legacy chunk delta Call changed the live invalid-slot behavior");
#endif
  require(first.state.read() == first.initial_state && first.out.read() == first.initial_out,
          "chunk delta wrote to its original state or output binding");
  const auto state = moved.state.read(), output = moved.out.read();
  std::cout << "BITS";
  for (auto value : {state.front(), state[slot_size], state.back(),
                     output.front(), output[dimension], output.back(), moved.scratch.read().back()}) {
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
    const auto id = std::string("lm.native.nvidia.chunk_gated_delta_rule.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.chunk_gated_delta_rule";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA chunk delta provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_CHUNK_GATED_DELTA_RULE_SHARED_AND_HOST_REPLAY_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
